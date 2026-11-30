# FINDINGS.md - findings with evidence (agentai fork)

## F1. tg_3s is a window speedometer, not speculation. 2026-11-15

Confidence: high (source read).

Evidence: tools/server/server-context.cpp print_timings_tg() (lines
602-619). Gate: n_gen >= 100 and 3s since last print. tg =
stats.n_gen_tps() = lifetime n_gen / total gen time. tg_3s = 1e6 /
(t_now - t_print_last) * (stats.n_gen - n_gen_last) = tokens since the
previous print over the elapsed window. Window base set at n_gen == 1
(line 3928-3929). Called per accepted token (lines 3952, 4101).

Sample from macube logs (Gyro Coder L, SYCL server, slot id 3):
tg = 8.98..9.18 t/s lifetime vs tg_3s = 12.07..12.72 t/s window. Window
can beat lifetime when early decode steps were slow (first-token/queue
stalls), so both are consistent.

Speculation is separate in this fork: can_speculate()/spec_draft paths
(3955+) need a draft chain. Gyro Coder L runs no draft model, so
speculation is off and tg_3s stays a plain timing stat.

Open question: whether n_gen counts multi-token steps under speculation
(if a draft were enabled). Not checked; speculation off in service.

## F2. Old build-vulkan.ps1 crash root cause. 2026-11-15

Confidence: high (read + reproduced shape).

Root cause: line 163-164 used Join-Path '$buildDir' (single-quoted ->
literal text "$buildDir"). Write-BuildInfo then wrote
build-vulkan\$buildDir\.build-info-vulkan.json; parent dir never exists ->
System.IO.File::WriteAllText threw IOException after configure, before
build. Script "did not work". Secondary bugs: hardcoded VS 2022
Professional dev shell path; MSVC "Visual Studio 17 2022" generator name;
no option set (no -InstallOnly/-Clean/-Portable). Fixed by the 11-15
rewrite from the build-sycl.ps1 template.

## F3. Portable copy collides with running binaries. 2026-11-15

Confidence: high (observed).

-InstallOnly copied build-vulkan\bin while a dll was held by a running
process: Copy-Item IOException "used by another process" on
ggml-base.dll in ~\.local\llama-vulkan. Rest copied; script continued.
Remedy: stop the holder or rerun -Portable after it exits.

## F4. strdup removed from first-party code. 2026-11-15

Confidence: high (grep + rebuild).

Call sites were 4 + 1 comment: examples/simple-chat/simple-chat.cpp lines
173/193 (llama_chat_message.content heap copy, freed by free() at cleanup)
and tools/mtmd/mtmd-helper.cpp lines 807/822 (out_text contract:
heap-allocated, caller frees with free(); mtmd frees via free() at
mtmd.cpp:1140). MSVC headers mark POSIX strdup __declspec(deprecated), so
clang emits "explicitly marked deprecated here".

Fix idiom: malloc + memcpy copy. mtmd-helper.cpp got static mtmd_stralloc()
under #ifdef MTMD_VIDEO (helper used only there; null src returns null,
call sites map null to -2). simple-chat.cpp got a local stralloc lambda
(std::string input, no null possible). Header contract comment now says
"always via malloc". Verified: cmake --build build-vulkan --target
llama-simple-chat llama-mtmd-cli rebuilt clean (mtmd.dll + both exes
relinked); grep strdup across first-party sources now 0 hits.

## F5. ~20 GB host RAM transient at prompt entry. 2026-11-15

Confidence: high (log lines + arithmetic + code read).

Not weights, not SYCL staging, not the PLE table: it is the server's own
host-side retention - prompt cache + context checkpoints - doubling up
during one `server_prompt_cache::alloc`.

Decisive log line (pid 64128, ctx 262144): 21185 @ t=144.39.972
`W srv alloc: - making room for prompt cache entry, removing oldest
entry (size = 4799.103 MiB)`, and 21195
`srv get_availabl: prompt cache update took 37219.74 ms` = 37.2 s stall
inside slot scheduling, which is the UI freeze the user saw.

Numbers that reconcile exactly:
- per checkpoint = 112.571 MiB, constant at spacing 512 AND spacing 8192
  -> fixed-size slab = the whole per-slot memory state. This arch is
  hybrid; the recurrent state is position-independent, so even a
  PARTIAL_ONLY save carries it whole. Source of the knob:
  `srv load_model: context checkpoints enabled, max = 32, min spacing = 8192`
  (log 16487).
- entry size = full state + N checkpoints:
  4799.103 = 1309.397 (state at 85163 tok, log 18993) + 31 x 112.571.
  5222.755 = 1733.049 (state at 115309 tok, 21183) + 31 x 112.571.
- peak around the alloc: popped-old 4799 + slot 2 live chain 3489
  + new state 1733 + the COADED-IN copy of the chain 3489 = 13.5 GiB
  pure, plus other slots' live chains -> 18-20 GB decimal, freed the
  moment the old entry is dropped and the slot re-adopts.

Degradation timeline: prompt eval healthy at ~5 ms/token through 20813
(t=93.19); ~51 min idle; inflection exactly at 21155 (16.2 ms/token
prompt, 149.05 ms/token decode) coincident with the 37 s cache update;
back to 4.41 ms/token prompt by 21451, decode still 207 ms/token,
tg recovers to 9+ t/s once the cache settles.

Code map (re-locate before any edit):
- `common/common.h:656` `cache_ram_mib = 8192` (fork default; upstream 512)
  -> log `limits: 8192.000 MiB`.
- `common/common.h:653` `n_ctx_checkpoints = 32`, `:655` `checkpoint_min_step = 8192`;
  args `-ctxcp/--ctx-checkpoints` arg.cpp:1700, `-cms/--checkpoint-min-step` arg.cpp:1708,
  `--cache-ram` arg.cpp:1720 area.
- `tools/server/server-context.cpp:302-326` `server_slot::prompt_save()`:
  size_ext(FLAGS_NONE) -> SRV_TRC "saving prompt with length" -> `alloc` 315
  -> `llama_state_seq_get_data_ext` D2H 320. Runs for idle slots
  ("saving idle slot to prompt cache").
- `tools/server/server-task.cpp:1711-1791` `server_prompt_cache::alloc`:
  checkpoints_size 1723-1726, state_size_new 1728, skip-if-over-limit
  1731-1735, drop-contained 1737-1748, pop-to-make-room 1750-1757 BEFORE
  the resize, `state_data_tgt.resize` 1760 with bad_alloc catch that halves
  the limit to 0.4*size() and calls update(), then
  `states.push_back({ prompt.tokens.clone(), prompt.checkpoints, ... })`
  1779-1788: `prompt` is a const-ref so the 31 x 112.571 MiB chain is
  COATED here while the live slot still owns its own -> the doubling.
- `tools/server/server-task.cpp:1793-1868` `::load` (f_keep >= 0.25 gate,
  set_data_ext then clear+shrink_to_fit, `prompt = std::move(...)`),
  `:1870-1901` `::update()` prints the "cache state" lines.
- `tools/server/server-context.cpp:2380-2419` checkpoint creation (evict
  over-limit front, "too close" dedupe, `update_tgt` PARTIAL_ONLY 2410,
  `update_dft` 2411, TRC "created context checkpoint %d of %d" 2416).
- `common/common.cpp:2240-2302` `common_prompt_checkpoint::size/update_tgt/update_dft`
  (resize then get_data_ext, GGML_ABORT on size mismatch);
  struct at `common/common.h:1205`.

Ruled out, with evidence:
- `W model has unused tensor per_layer_token_embd.weight
  (size = 28800138240 bytes) -- ignoring` (log 3085/12759/16287, every
  boot): the PLE table is NOT resident for the -noPLE main model. 26.83
  GiB, but it is never touched.
- file bytes (`cmd /c for %F`): main gguf 29,575,364,128 B (27.54 GiB)
  on E:; PLE gguf 28,800,139,200 B (26.83 GiB), `C:\DataVolume\...`
  EXISTS (D: absent). Load-time is excluded by the user's own framing
  anyway.
- `-lm none`: `common/arg.cpp:2692-2709`; loader sets use_mmap=false,
  use_direct_io=false at `src/llama-model-loader.cpp:586-587`;
  `common/fit.cpp:58` forces NONE for fit probing; `src/llama.cpp:458`
  for metadata-only. No 20 GB host commit at load.
- SYCL host alloc sites (all far under the peak):
  `ggml/src/ggml-sycl/common.cpp:26` ggml_sycl_host_malloc,
  ggml-sycl.cpp:713/798 probe, :969 aligned_malloc_host,
  :1575 ggml_backend_sycl_host_malloc, pool look_ahead :1777 /
  MAX_POOL_SIZE :1946; `fattn-buffers.cpp:37` malloc_device.

## F6. Checkpoint slabs refcounted + slot-side budget. 2026-11-16

Confidence: high (compiles both recipes; semantics read through).

Applied patch for the F5 transient, two parts:

1. Shared slabs. `common/common.h` `common_prompt_checkpoint` data members
   became `std::shared_ptr<ckpt_data>` (default-init to a fresh empty
   vector), `#include <memory>` added. Every write swaps in a fresh buffer
   before filling (`update_tgt`/`update_dft` at `common/common.cpp:2278`/
   `:2297`), so an aliased snapshot is never mutated through another owner.
   `clear`/`clear_tgt`/`clear_dft` drop OUR ref (assign fresh) instead of
   clearing in place - an aliased cache entry keeps its bytes.
   Consumers: `size/empty/load_tgt/load_dft` deref; `server-context.cpp`
   `common_speculative_get_state(..., *cur.data_spec)` (2426) and
   `..._set_state(..., *it->data_spec)` (3443) pass the vector through;
   the DBG read at 3160 became `ckpt.data_dft->size()`.
   Net effect: the 31 x 112.571 MiB chain copy in `server_prompt_cache::alloc`
   (`:1782`) is now a list of refcount bumps, so the save-time transient
   collapses to the state vector only (~1.7 GiB seen).
   Invariant kept: writes happen at the freshly-emplaced node
   (`server-context.cpp:2401`), reads happen later (3410-3452 restore,
   3610) - aliasing stays immutable-after-write.

2. Slot-side budget. `server_prompt_cache::alloc` takes `size_t size_extra`
   (`tools/server/server-task.h`/`.cpp`), folds it into both the skip-if-over
   check and the make-room loop via `size_total`, and the WARN now prints
   "(+ N MiB held by slots)". `server_slot::prompt_save` forwards it.
   `server-context.cpp` impl gained `slots_ckpt_size()` (sums
   `slot.prompt.checkpoints` over all slots), called at the two `prompt_save`
   sites (1691 selection path, 2502 idle-slot path). So `--cache-ram` now
   bounds cache + slot-side retention, not cache alone.
   Not touched: `server_prompt_cache::update()` (still cache-side only),
   the bad_alloc catch that halves `limit_size`, and the per-slab size itself
   (112.571 MiB is this arch's whole-state snapshot, unchanged by design).

Gate: `.\build-vulkan.ps1` (cl + Ninja, 152 targets) and `.\build-sycl.ps1`
(icx, 205 targets) both green incremental; `test-recurrent-state-rollback`
links green. Fixture route dead on Windows/shared: `tests/CMakeLists.txt:155`
guards the archs target + the rollback variants behind
`NOT WIN32 OR NOT BUILD_SHARED_LIBS`, so neither tree has a `test-llama-archs`
target and no dummy gguf is generated. Feed the binary a real hybrid gguf.
Runtime verdict 11-16: `build-vulkan\bin\test-recurrent-state-rollback.exe`
on `E:\DataVolume\Models\Qwen3.8-27B-UD-Q4_K_XL\...gguf` (`qwen35`,
`-c 256 -ub 32 -ngl 0`, 2m52s) passed both fills - "recurrent rollback
checkpoint restored successfully" + "multi-seq split replay matched (max diff
0, nmse 0)". That covers part 1 (`update_tgt`/`load_tgt` at test:379/:380) on
CPU. Part 2 (`alloc(size_extra)`) is server-side only; its gate is the user's
E2E on the live service (long chat >=100k tok, watch "prompt cache update
took" and RAM), which runs the patched binaries today.

Open question: `spec_ckpt` (per-slot, line 260) is not counted by
`slots_ckpt_size()`; it is the speculative impl stash, tiny next to a slab.

Open question: exact byte layout behind 112.571 MiB not re-derived from
`src/llama-memory-recurrent.cpp` (state fns there carry different names;
grep for state_seq_size|state_seq_get_data|PARTIAL_ONLY finds nothing).
Constant-across-spacing + the two size identities are what pin the
diagnosis, so a future patch must re-locate the state-size source itself.

## F7. qwen4exp -sm tensor gate: meta subgraph rebuild AV. 2026-11-16

Confidence: high (source read + cdb decode of the fault + green gate).

Four hunks stack up for `qwen4exp` (MoE, `ffn_down_exps.weight` =
PARTIAL, `output.weight` = axis 0) to run `-sm tensor` on the 2x Arc B70
build. COMMITTED 11-17 as `97e230c8f` (21 insertions / 7 deletions, two
files, not pushed). Full write-up: `private/TENSOR-PARALLELISM.md`.

1. Arch gate: `src/llama-arch.cpp` `llm_arch_supports_sm_tensor()` had a
   deliberate exclusion for qwen4exp (upstream `36b101543`). Removed, so
   qwen4exp may use tensor split. Without it the load aborts before
   graph build (`common_init_: failed to load model`).

2. Meta split-state: `ggml_backend_meta.cpp` `handle_bin_bcast`
   (~548-559) only matched src0 split + src1 replicated + src1 MIRRORED.
   qwen4exp's MoE routing does the reverse (replicated operand on the
   left, split on the right), so an elementwise binary with a split
   operand fell through to the assert at :537. Generalized to both
   operand orders: if one side is MIRRORED and the other is a real axis
   with `ne[other_axis]` 1 or matching, return the split side. PROVEN at
   graph construction (every SPLIT_STATE traces through `result_output`,
   no :537 abort) in `build-vulkan`.

3. The AV (dangling `cgraph_main`), in `ggml_backend_meta_graph_compute`:
   `ggml_backend_meta_context` keeps per-backend `cgraphs[]` (main graphs
   for each subgraph) allocated out of a shared `backend_ctx->ctx`. The
   alloc block (2258) runs when `max_nnodes_raised || n_subgraphs >
   max_subgraphs`; it resets `ctx` then allocates `cgraph_main` for
   `i < n_subgraphs` (2274). The fill loop (2287-2304) writes
   `cgraph_ij->n_nodes` (2293) for `i_graph < n_subgraphs`. A graph with
   FEWER subgraphs resets this ctx and only fills its own low slots; a
   later graph with MORE subgraphs but the SAME nnodes does not re-reset,
   so its high-index `cgraph_main` still points into the reset-away ctx.
   Fault = `mov dword ptr [r14+4], eax` = line 2293, `r14` = slot-96
   `cgraph_main` (last of 97 subgraphs). cdb live attach (PID 297008-era):
   real backend_ctx = 0xc84a05d3f0; slots 0..7 contiguous at spacing
   0x4CA10 (full 7184-node cgraph); slot 96 ~223 MiB BELOW the fresh
   block = stale, from a prior reset. `i_graph` 96 is a VALID index.
   Not a race: at the fault instant the other `server_queue` worker sat
   idle in `worker_loop`; the faulting thread is the decode thread.

   Fix: allocate the HIGH-WATER count, not `n_subgraphs`:
   `for (i < backend_ctx->max_subgraphs)` at 2275. `max_subgraphs` is the
   monotone max (2259) so every later fill bound stays covered;
   `bcj.cgraphs.size() == max_nnodes >= max_subgraphs`. Aux graph/node
   arrays (2263-2264, 2277-2284) already size off max_subgraphs.

4. Host-view pass-through: `ggml_backend_meta_graph_compute` kept a node
   in the meta graph unless its `view_src` lived on a host buffer AND
   `view_src->op == GGML_OP_NONE` (the FIXME at :2029 node loop, mirrored
   at :2201 split loop). The qwen4exp fixture puts a RESHAPE view of a
   host-backed GET_ROWS *result* in the graph, so the guard fell through
   to `simple_tensor` -> `GGML_ASSERT(ggml_backend_buffer_is_meta)` at
   :476. Relaxing both guards to any host-backed view is what clears it;
   the lookalike at :2165 (on `next->view_src`) is untouched.
   Pinned by temporary instrumentation, since reverted.

Vulkan-execution-path evidence: the AV reproduces under `-sm tensor` with
Vulkan, and the CPU-only gate (`-ngl 0`) succeeds. Disabling fusion +
graph-optimize (`GGML_VK_DISABLE_FUSION=1` +
`GGML_VK_DISABLE_GRAPH_OPTIMIZE=1`) still AV'd, so it is not a fusion
artifact. DSV4_HC fusion ruled out. `cgraph->uid` is always 0 for llama
main graphs (ggml.c:7637), so `needs_rebuild` (1989) is ALWAYS true and
the UID-skip path never runs.

Gate verdict: `build-vulkan` rebuilt with all four hunks; ran
`llama-cli.exe -sm tensor -fit on -ngl 99 --ple ...` on
`Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0-noPLE.gguf`: prefill 62 tok + eval
16 tok, coherent, 15 graphs reused, no AV, no :537
(`Temp/opencode/gate-hunkD6.log`). See BACKLOG B7.

## F8. UI assets: the build dies on the version bump. 2026-11-19

Confidence: high (source read + `cmake -P` gates on this box).

Root cause chain, `tools/ui/CMakeLists.txt` + `scripts/ui-assets.cmake`:
- Version derived from build number: `CMakeLists.txt:26-27` sets
  `HF_UI_VERSION = b${LLAMA_BUILD_NUMBER}`; this tree builds 11383, so the
  fetch asks for `b11383`.
- The bucket has no `b11383` yet: `curl.exe -s -I` on
  `https://huggingface.co/buckets/ggml-org/llama-ui/resolve/<v>/dist.tar.gz.sha256`
  gives 404 for `b11383`, 302 for `b11382` and for `latest`. Upstream
  publishes the UI build behind the C++ build bump, so the newest build
  number can be ahead of the bucket.
- Before this fix the candidate list was only `{b11383, latest}` and the
  download accepted anything carrying `index.html`. `latest` serves a NEWER
  tree of a different layout (96 files: `_app/immutable/{assets,chunks,entry,nodes}`,
  `recommended-mcp/`, `service-worker.js`), with no `bundle[hash].js`, no
  `bundle[hash].css`, no `workbox[hash].js`. That tree embedded and the build
  died later at embedding time on the `ui_validate_assets` FATAL_ERROR.
- No lever the user lifts fixes this honestly: `HF_UI_VERSION`
  (`CMakeLists.txt:24-25`) is the only env var on the path and pinning it is
  a lie, not a fix. Builds must work with zero env-var setting.

Fix, `scripts/ui-assets.cmake` (+70 / -23, NOT committed as of 11-19):
1. `ui_missing_assets` (67-131): the required-name predicate split out of
   `ui_validate_assets` (135-153) so one list drives both the hard fail and
   the download retry. Required: `index.html`, `manifest.webmanifest`,
   `sw.js`, `build.json`, `version.json`, `bundle[hash].js`,
   `bundle[hash].css`, `workbox[hash].js`.
2. `version_candidates` (445-465): requested build, then a bounded walk back
   3 builds (`b11382`, `b11381`, `b11380`), then `latest`. The walk back is
   what clears a bump the bucket has not published.
3. `hf_download` (467-565) validates the EXTRACTED tree before stamping: on
   missing assets it names them, wipes `DIST_DIR` and moves to the next
   candidate. The stamp (615) is written only after a verified tree, and it
   is keyed by the REQUESTED version (`stamp_key = bucket|VERSION`, 598) -
   not the resolved one - so later builds reuse the fetch without re-hitting
   the bucket.
4. Fallback (627-637): warn and embed nothing instead of dying, and name the
   offline escape in the message (extract a llama.cpp release archive to
   `tools/ui/dist`).

Priority order unchanged (570-574): pre-built `tools/ui/dist` beats npm beats
bucket, so a staged tree short-circuits the whole chain and touches no
network.

Gates (`cmake -P scripts/ui-assets.cmake`, `UI_SOURCE_DIR` at an empty dir so
priority 3 is exercised, `LLAMA_UI_GZIP=OFF`):
- `HF_VERSION=b11383`: sha256 for `b11383` denied -> `b11382` "archive
  verified and extracted" -> stamp `ggml-org/llama-ui|b11383` (resolved
  `b11382`) -> "UI: embedded 70 assets".
- `HF_VERSION=latest`: "archive from latest is missing required asset(s):
  bundle[hash].js, bundle[hash].css, workbox[hash].js" -> dist wiped -> no
  stamp -> "no assets available" warning -> "UI: embedded 0 assets", script
  still returns so the build proceeds without an embedded UI.
- Real build: `.\build-vulkan.ps1` incremental -> `[761/762]` + "Build
  successful!" through the staged `tools/ui/dist`, zero env vars set.
- Tree check against the predicate: `tools/ui/dist` = 70 files, complete
  (`build.json`, `version.json`, `workbox-b3c04f83.js`, `bundle.BpZvsZVe.js`,
  `bundle.BHySb6NS.css`); the `latest` tree = 96 files, fails on the three
  names above.

Deduped (11-19): `version_candidates` appended `latest` unconditionally, so an
explicit `HF_VERSION=latest` asked twice and the second pass reported "local
dist.tar.gz matches checksum". Guarded with `if(NOT "latest" IN_LIST cands)`
so each candidate is asked once; gate now shows a single `latest` attempt.

Caveat: the staged tree is `b11382` while this build is 11383, so the
embedded UI reports b11382 in `build.json` against a 11383 binary. UI-side
stamp only; no server route touched; not a verified run.

Open question: whether upstream means `latest` to point at a newer,
still-shippable layout. The predicate keys off b11382-era names, so it must
follow any upstream layout change - re-locate `ui_missing_assets` before
trusting a future bucket tree.

## F9. Tensor-parallel symptoms reproduce over POST, no llama-cli. 2026-11-20

Confidence: high (observed on this box, one request at a time).

Route: `POST http://localhost:8080/v1/chat/completions` on the live router
(build `b11387-708a9a3fc`). Auth: header `Authorization: <43 x 'A' + '='>`;
the 42-x-'A' form in the macube docs and an `api_key:` header both answer 401
`authentication_error`; `X-Api-Key:` takes the same key. `/props` answers only
with a key now, and reports router level: `role: router`, `max_instances: 1`,
`models_autoload: true`, `model_path: none`. Payload shape
`{"model":"<id>","messages":[...],"temperature":0,"max_tokens":N}` with
`curl --max-time 900` or more. `/v1/models` lists 58 ids; `tp-` marks the
tensor-split variant of a file, `mtp-` marks the spec-decode one, so `mtp-tp-`
combines both.

All run with prompt "Capital of France is ", `temperature: 0`:

| id                     | verdict
| ---                    | ---
| `Qwen3.8-Flash-Next-Gyro-Coder-L` n=512: content `Paris`, `n_out` 34,
  `finish_reason` stop, 7.30 prompt t/s, 32.64 decode t/s. Healthy control.
| `Qwen3.8-Flash-Next-Gyro-Coder-tp-L` n=32 and n=512: `n_out` 1, `content`
  and `reasoning_content` both empty, finish stop, decode 0.00 t/s. Same on
  both runs. TP emits EOS as the first token.
| `Qwen3.8-Flash-Next-Gyro-Coder-tp-TQ2_0` n=32: `n_out` 10, reasoning "The
  user is asking about the capital of France", `content` empty, finish stop.
| `Qwen3.8-Flash-Next-Gyro-tp-M` n=512 and n=2048: `n_out` 34, reasoning
  restates the prompt as "Cap de France", `content` empty, finish stop.
| `Ternary-Bonsai-2-27B-PTQ1_0` n=32: content `Paris`, healthy control.
| `Ternary-Bonsai-2-27B-tp-PTQ1_0`: HTTP 500 "model name=... failed to
  load". This is the `llama-cli -sm tensor` exit 253 failure, reached at the
  server instead.

Two live TP symptoms, both reachable without `llama-cli`:
1. PTQ + tensor split: instance never loads (500).
2. TQ + tensor split: loads and generates, but EOS lands immediately and no
   `content` token is ever produced.

Caveats:
- A `thinking: false` request came back with `prompt_tokens: 4`, so that
  payload did not reach the template as intended. Not a datum.
- Instance-level props are not reachable through the router (`/props` stays at
  router level), so the id -> file mapping and per-instance args, including
  `-sm`, are macube-side and unverified here.
- `models_autoload: true` with `max_instances: 1`: each request can evict the
  loaded instance, so the instance that answers a request is the requested
  model, not the one loaded before.

Open question: the missing tensor-split piece for these quant types is still
unnamed. The table above is the symptom, not the cause. See
`private/TENSOR-PARALLELISM.md` for the working doc.

## F10. Tensor-split output head is stitched wrong, not broken. 2026-11-20

Confidence: medium (two POSTs on the live router, same file, with and without
`--split-mode tensor`).

Evidence, first sampled token at `temperature: 0`, story prompt, `top_logprobs: 8`:
- `Qwen3.8-Flash-Next-Gyro-Coder-TQ2_0`: picks id 1596 `We` at `-0.0015`, and
  the runner-up id 760 `The` sits `-6.9` behind it. Peaked, as expected.
- `Qwen3.8-Flash-Next-Gyro-Coder-tp-TQ2_0`: picks id 248069 `
</think>

` at `-1.49`,
  with id 248046 `` second. Its top 8 spreads about one logprob
  apart and `The` sits only `-1.16` behind the winner. Same file, same
  template, same greedy step.

So the TP logits are not noise. They are a plausible distribution whose peak has
been knocked down by roughly 5 logprob, and the argmax falls on a special-token
row of `output.weight`. Generation then ends at step one, which is why the
earlier short-prompt cases looked like "reasoning restates the prompt": the one
token is routed to the reasoning or the answer channel by the template.

Where to look, in load order:
- `output.weight` is `GGML_BACKEND_SPLIT_AXIS_1` (`src/llama-model.cpp:591-595`),
  so `handle_mul_mat` (`ggml/src/ggml-backend-meta.cpp:594-599`) returns output
  `AXIS_0`: the vocab is split across devices and a reduce step stitches it.
- Slice rounding for that split is the only place these ids differ from the
  healthy control: `Qwen3.6-27B-tp-Q6_K` answers `Paris.` under the same
  TP path at 8.16 decode t/s, so stock k-quants survive the stitch and the
  fork's own types (TQ*, PTQ1_0, PQ2_0) do not.
- `GGML_META_DEBUG=<n>` (`ggml/src/ggml-backend-meta.cpp:444-445`) turns on the
  `SPLIT_STATE:` dump (`:1132`), printing per-device extents and the axis per
  tensor. Diffing `output.weight` between a healthy id and a failing id is the
  next datum.

Caveat: the live server cannot be re-run with that env set, so the dump needs a
local runner, and `llama-cli` is out on this box. Not yet proven which leg of
the stitch is at fault.

## F11. The TP reduce is inherited, and the two-device butterfly reads as sound (added 11-20)

Confidence: high for the reading. Zero for causality - the failing leg of the
stitch is still unnamed, so this is diagnosis, not conclusion.

Evidence: ggml/src/ggml-backend-meta.cpp read end to end, fork vs
C:\Users\admin\source\ai\llama.3nary (2541 vs 2496 lines, common prefix
84 / suffix 258). The only content deltas are my split-alignment guard
(ggml_backend_meta_check_split_ne replacing the three
split_state.ne[s*n_bufs + j] % blck_size asserts at :1366 memset, :1467 set,
:1595 get) and ggml_backend_dev_is_meta being made static (:85). So the
AllReduce, the delay walker, the copy-out and the split rules came down from
3nary verbatim. They are not fork inventions.

n_backends == 2, no NCCL-style comm:
- n_reduce_steps = ceil(log2(n_devs)) (:1837) = 1. comm_allreduce is looked up
  on device 0 (:1861-1864) and is null for Vulkan, so allreduce_fallback
  (:2347) runs.
- The reduce target is the last node of the subgraph,
  bcj.cgraphs[i].cgraph_main->nodes[n_nodes-1] (:2380/:2381). The subgraph
  closes on the PARTIAL node (:2219 new_subgraph = ... axis == PARTIAL).
- Butterfly (:2424-2446): with 2 devices offset_j starts at 1, so
  push_data(0->1) and push_data(1->0) are issued first, then both ADD computes.
  The copies are cross-backend, hence synchronous at the transfer, so each
  reads its source before either device writes. node_red (:2390-2397) is a view
  onto the destination, so both devices end holding a+b. Correct as read.
- Zero-sized slices: a device with no compute gets SCALE by 0.0f (:2358-2360)
  instead of being skipped, and the delay propagates that flag forward
  (:2230-2239). Note the FIXME at :2358 - 0.0f * NaN is NaN.
- The last subgraph is exempt from the reduce (:2472 i < n_subgraphs - 1) and
  the read-out has no PARTIAL case at all: ggml_backend_meta_buffer_get_tensor
  (:1637-1668) and ggml_backend_meta_get_tensor_async (:1948-1981) both stop at
  default GGML_ABORT("fatal error"). A graph ending on a PARTIAL node cannot be
  read. Live hazard, not our symptom: our runs abort nowhere.
- The MoE delay (:2052-2250) is justified by linearity, AllReduce(a+b) ==
  AllReduce(a)+AllReduce(b), and gated on sum being MIRRORED (:2192) and on
  both branches carrying the same compute flag (:2196-2203). Sound as read.
- srcs are queried with assume_sync = true (:882), promoting PARTIAL to
  MIRRORED (:614). That is why the Hadamard sign mul survives the rules:
  MUL(PARTIAL, MIRRORED) is seen as MIRRORED/MIRRORED. With assume_sync false
  the same pairing dies in handle_generic (:534-536) as UNKNOWN.

Two notes retire earlier claims:
- output_resolve_row is NOT fork-only. 3nary has it at src/llama-context.cpp:1032,
  fork at :1035. The logits read path is shared, so it is not the fork delta.
- llama-cli.exe IS present under build-vulkan\bin (with llama-bench.exe,
  llama-batched-bench.exe, llama-tokenize.exe; no llama-prog.exe, no
  llama-logit-stats.exe). The debug switch is GGML_META_DEBUG at :452-453, the
  dump at :1170, and the dump is GGML_LOG_DEBUG, so it needs -lv as well.

Carried from F10 and still open: which leg of the vocab-split stitch is at
fault for the TQ family. Not proven.

## F12. The TP sign mul is fed a mismatched ne[0], and the meta device never offsets a MIRRORED src (added 11-20)

Confidence: high for the mechanism (dump + code read). Medium for causality of the
no-tokens symptom - the corrupted value was never observed directly.

Evidence: GGML_META_DEBUG dump of Qwen3.8-Flash-Next-Gyro-Coder-TQ2_0-noPLE
-sm tensor -lv 5, deduped, over the Hadamard/MoE nodes. One line, verbatim shape:

  {ffn_moe_swiglu-0[GLU, 0, {256x1, 384x1}], prism.hadamard.signs.640[NONE, MIRRORED, {0x1, 0x1}]}
    -> node_106[MUL, 0, {256x1, 384x1}]

src0 is split on axis 0 (256 on device 0, 384 on device 1). src1 is MIRRORED, so
per F11 MIRRORED means full-size on every device: init_tensor_impl (:1224-1236)
shrinks ne only when split_dim is a real dim, and MIRRORED is outside GGML_MAX_DIMS,
so the local copy keeps all 640. set_tensor (:1532-1536) and set_tensor_async
(:1927-1931) replicate the whole vector to every buffer, so the data is right.
What is wrong is the read: srcs are wired at (:1296-1303) to
simple_tensor(src[i], j) with no offset anywhere in the file, so device 1
multiplies its slice of columns [256:640] against signs[0:384].

The rule that lets it through is handle_bin_bcast (:561-572), which compares TOTAL
extents (:569-570: src1->ne[axis] == src0->ne[axis], 640 == 640) and never looks at
the per-device slice. Its own comment (:557-560) states the intent as "each device
applies the op between its own slice and its local copy of the replicated operand",
which is only true for a scalar or a length-1 operand. The guard is toothless here.

What the backends then do with a per-device MUL whose ne[0] disagrees with src1:
- CPU: apply_binary_op (:93-106) walks src1 rows, nr0 = ne00/ne10 = 256/640 = 0,
  so the loop body never runs and the node writes nothing. The MoE intermediate
  comes back as whatever the compute buffer held before.
- Vulkan: the binary shader runs over the dst extent and takes src1 modulo ne10,
  so it reads the prefix window, i.e. signs[0:256] and signs[0:384].

Both are wrong in different ways. Neither aborts, which is why the run reports
eval time = 0.00 ms with no error and hands back plausible-but-broken logits.

Scope of the hazard, from the same dump: node_106 is the only mirrored-vs-split
pairing with equal total extents. The trunk Hadamard is safe -
  {hc_mixed-0 (reshaped)[RESHAPE, MIRRORED], prism.hadamard.signs.2560[NONE, MIRRORED]} -> node_99[MUL, MIRRORED]
is MIRRORED against MIRRORED, full on both devices, aligned trivially. The block
matmul halves are safe too: node_101/node_108 apply prism.hadamard.128 as a
MUL_MAT over 128-wide blocks, and 256 and 384 are both multiples of 128, so the
block decomposition needs no cross-block coupling. Only the elementwise sign
vector needs the window, which is why the split-alignment guard never fired.

Consistent with the bisect datum already in hand: -sm tensor on 2 devices is
broken, -sm tensor -dev Vulkan0 is sane (n_bufs == 1, no window needed), -sm layer
is sane (the sign mul lands wholly inside one device). And with F10: the logits
peak is knocked down by roughly 5 logprob and the argmax falls on a special-token
row, which is what a wrong-sign half of the MoE intermediate buys.

Not proven: the actual corrupted numbers. To name them would take a value-level
datum, which no built tool gives us cheaply (no llama-prog, no llama-logit-stats
under build-vulkan\bin).

One design note, so the shape of the repair is honest: retagging the sign tensors
as AXIS_0 in src/llama-model.cpp get_tensor_config is not available. signs.2560
serves a MIRRORED activation too, and a split-vs-MIRRORED pair with extent != 1
dies in handle_generic (:534-536) as UNKNOWN. A tensor cannot be both replicated
and sliced at once, so the window has to be built per use site, in the meta device.

## F13. The TQ2_0 CPU impl is inherited verbatim; the fork delta is the type table (added 11-20)

Confidence: high (line-for-line compare, both trees read).

Evidence: fork against C:\Users\admin\source\ai\llama.3nary, function bodies and
windows compared with Temp\opencode\fextract.js / tw.js:
- ggml_vec_dot_tq2_0_q8_K: x86 arch/x86/quants.c fork 1508-1572 vs 3nary 1584-1648, 65
  lines, 0 differing. arm arch/arm/quants.c 1574-1683 vs 1645-1754, 110 lines, 0
  differing. riscv vl128 6300-6380, vl256 6382-6451, dispatch 6454-6467 - same line
  numbers in both, 0 differing. There is no ISA-specific work to port: the SIMD
  branches under ggml-cpu/arch/* are 3nary's.
- ggml_vec_dot_tq2_0_q8_K_generic (ggml-cpu/quants.c 561-591 vs 657-687), quantize_row_tq2_0
  (:141-145 vs :121-125), quantize_row_tq2_0_ref (ggml-quants.c 2912-2942 vs 2569-2599),
  dequantize_row_tq2_0 (:2997-3014 vs :2654-2671): all 0 differing.
- Traits tables: ggml.c [GGML_TYPE_TQ2_0] at fork :1028 vs :942 identical; ggml-cpu.c
  [GGML_TYPE_TQ2_0] at fork :649 vs :419 identical (from_float quantize_row_tq2_0,
  vec_dot ggml_vec_dot_tq2_0_q8_K, vec_dot_type Q8_K, nrows 1). block_tq2_0 and its
  static_assert (ggml-common.h :354-355 vs :324-325) identical: sizeof == sizeof(half) + QK_K/4.
- ops.cpp carries TQ2_0 at 7 sites (add, add1, acc, out_prod, set, get_rows, clamp), 7 on
  both trees. The windows differ only at neighbours: the fork lists Q6_0_ROCMFPX and
  Q8_0_ROCMFPX where 3nary lists MXFP4 and NVFP4. The TQ2_0 labels themselves align.

The enum is where the trees actually diverge (ggml/include/ggml.h, both starting at
GGML_TYPE_BF16 = :420): fork reaches COUNT :458 with 26 entries, 3nary :438 with 16.
- fork-only: Q4_0_ROCMFP4, Q4_0_ROCMFP4_FAST, Q6_0_ROCMFPX, Q8_0_ROCMFPX, Q3_0_ROCMFPX,
  Q2_0_ROCMFPX, TQ2_T, TQK6, TQK7, TQP5, TQP6, TQP7.
- 3nary-only: PQ2_0, MXFP8.
- shared and relevant: TQ1_0, TQ2_0, PTQ1_0 are on both.

So the tensor impl that fails under -sm tensor is not a fork invention on the CPU side
either, which retires the second half of the earlier "TQ impl is the fork delta" premise.
Combined with F12 the fork-local suspects are down to: the meta device windowing
(`init_tensor_impl` src wiring), the SYCL rejection guards (:6499/:6571/:6694/:6700),
and the Vulkan pipeline registration rewrite.

## F14. Vulkan registers no per-type MMQ for TQ2_0; the fork rides a unified coopmat pipeline map (added 11-21)

Confidence: high (source read, both trees + git).

Evidence: ggml/src/ggml-vulkan/ggml-vulkan.cpp, fork 17090 lines vs
C:\Users\admin\source\ai\llama.3nary 19866 lines. TQ2_0 hits: 13 fork, 23
3nary.

What 3nary registers and the fork does not:
- 6 per-type MMQ tables for TQ2_0: pipeline_dequant_mul_mat_mat_f16 (:4659),
  _id f16 (:4700), _mat f32 twice (:4774/:4912), _id f32 three times
  (:4820/:4962/:5011), plus .f32acc variants (:5092/:5141/:5172).
- 2 support switches for the MMQ selectors (:7795 get_mul_mat_mat_pipeline,
  :7971 get_mul_mat_mat_id_pipeline).
The fork has zero hits for pipeline_dequant_mul_mat_mat or
ggml_vk_get_mul_mat_mat_pipeline. It replaced those arrays with
device->pipeline_matmul, a map keyed {src0_type, src1_type, mul_mat_id, f16acc}
(:2341 insert, :6321-6336 lookup with the f16acc-fallback retry).

How TQ2_0 gets matmul in the fork instead:
- non_lut_quant_types[] (:2289-2292) lists TQ1_0 and TQ2_0 beside the K-quants,
  so the loop at (:2423-2431) creates matmul_quant_f16_f16acc / matmul_quant_f16
  for it, with the type passed as specialization constant MmTypeA (:2278) rather
  than as separate SPIR-V.
- The tile table pick (:2428) routes TQ1_0/TQ2_0 to tc_mmq_k beside the K-quants.
- What is shared verbatim: the vec f32 (:3188), vec f16 (:3229), vec id (:3301),
  dequant (:3384), get_rows (:3426), get_rows_f32 (:3468) pipelines match the
  3nary lines (:5277/:5306/:5362/:5426/:5456/:5486) text for text.
- Both op-support tables accept TQ2_0 as fall-through: mul_mat/mul_mat_id at
  (:15927) and get_rows at (:16046), against 3nary (:18237/:18344).

Two consequences, and both are load-bearing for the port:
- The fork file is clean in git (git status --porcelain lists only
  ggml-backend-meta.cpp from ggml/src, plus the sycl files and untracked
  ggml-sycl/tqp.hpp). The unified map and the TQ2_0 registration are committed
  fork history, not session work.
- TQ2_0 mul_mat is already answered yes on Vulkan by the map lookup, which is why
  the -sm tensor run reaches eval on both devices and why -sm tensor -dev
  Vulkan0 answers Paris. So the Vulkan half of the TP Hadamard repair needs no
  new shader: the fault F12 names lives in the meta device, one level above the
  backends, and a fix there serves CPU, SYCL and Vulkan at once.

Open still: B12 scope. The window in init_tensor_impl (:1296-1303) is the
candidate, and the three design questions stay with the user.

## F15. The TP allreduce blocks on the host: SYCL drains both queues per reduce, CUDA and CPU are clean (added 11-23)

Confidence: high (source read, ggml-backend-meta.cpp, ggml-backend.cpp, ggml-sycl.cpp, ggml-cuda.cu, ggml-cuda/allreduce.cu, ggml-cpu.cpp).

Evidence: the 8.1 t/s vs 39.0 t/s gap on `-sm tensor` is not inherent
tensor-parallel cost. Per forward pass the meta device runs ~96 allreduces
(ffn_moe_down x48, linear_attn_out x36, attn_output x12) over partials of
~16-32 KB. Bandwidth of that bytes is noise; the cost is the round trip.

Flow: ggml-backend-meta.cpp graph_compute (:2564-2593) enqueues both backends
async, then calls the backend comm hook (`comm_allreduce` at :2583) or the
butterfly fallback (:2448-2561) built from cross-device
`ggml_backend_tensor_copy_async` (:2489). ggml-backend.cpp (:511-530): when
the dst backend's `cpy_tensor_async` refuses, the copy falls to
synchronize(src) + synchronize(dst) + blocking host-staged get/set.

Per backend, on the same 2-device TP hot case (F32/F16 contiguous):
- CPU (ggml-cpu.cpp :200/:201): `cpy_tensor_async` NULL, `synchronize` NULL.
  Fallback is synchronize no-op x2 plus plain host memcpy. No GPU sync. Clean.
- CUDA (ggml-cuda.cu :976-1272): registers its own comm. NCCL path (:1014-1085,
  Linux default) enqueues ncclAllReduce stream-async, zero CPU blocking.
  internal path (:1090-1135 -> allreduce.cu :748, Windows default) is a fully
  async pinned-host pipeline: D2H to `host_large[i]` + per-chunk events
  (:641-650), peer `cudaStreamWaitEvent` + H2D to `dev_tmp[i]` (:676-679),
  add kernel after the h2d event (:688-699). No cudaStreamSynchronize in the
  hot path. Clean.
- Vulkan: registers no comm, so the butterfly fallback bites; the cross-device
  `ggml_backend_vk_cpy_tensor_async` (:13767) returned false, forcing the
  both-device sync + blocking staged copy 96 times per token. Fixed in session
  (Phase-1: drain src device only, host-visible staging, async write into dst
  transfer ctx). Built fresh 11-21 19:43, gate deferred by the user.
- SYCL (ggml-sycl.cpp :6973-7233): registers its own comm, and it still
  blocks. F16 path (:7120-7123) and FP32 small path (:7145-7159):
  `q0->wait(); q1->wait();` drains BOTH queues, then 2x `dev2dev_memcpy`
  (:755-802), synchronous in every mode (L0 immediate copy, P2P `.wait()`,
  host staging malloc + D2H wait + H2D wait). 6 blocking waits per allreduce,
  ~96 per token: same class as the Vulkan fault. BF16 large path (:7174-7212)
  waits only the compress events, and is already targeted.

Design consequence for the SYCL port: `dev2dev_memcpy` is shared by
buffer_cpy_tensor (:805/:844) and split matmul (:3548), so its behavior stays.
New logic goes in the comm path only. The two devices live in SEPARATE SYCL
contexts (:7112-7113: raw peer-USM q->memcpy is a silent no-op), so no single
pinned USM buffer serves both directions; a persistent pageable host malloc
is driver-mediated and reachable from both queues. CUDA-internal is the
pattern to copy: event-chained copies, zero CPU waits.

One hazard the persistent staging must close: allreduce g's H2D read of a
host staging buffer and allreduce g+1's D2H write of the same buffer sit in
independent queues. The meta device never syncs between consecutive
allreduces, so the staging needs a recorded read-done event chained into the
next D2H, like CUDA's `host_large_read_done` (:632-634). Buffer growth must
wait both queues before freeing old staging (rare, first call and sizeups).

API note (oneAPI compiler 2026.1): the staging copy idiom inside a command
group is `handler::memcpy(Dest, Src, bytes)` (:2047, host ptr or USM ptr on
either side). `handler::copy` is (Src, Dest, elements) with same-T deduction
(:2060); void* arguments fail to instantiate.
F16 Vulkan TP verdict (2026-11-23): instrument Qwen3.8-Flash-Next-Gyro-Coder-TQ2_0-noPLE + --ple,
build-vulkan exe carrying the Phase-1 cross-device async copy in
ggml_backend_vk_cpy_tensor_async (:13766):
- -sm tensor 2 dev: 6.98 and 6.35 t/s vs the 8.1 baseline. Slower.
- -sm layer 2 dev: 12.61 t/s vs the 22.9 baseline. This path takes no
  cross-device copy, so the Phase-1 fix is not the only suspect.
- Both runs: greedy temp 0 reasoning echoes the prompt, then the CLI loops
  the > prompt for 3e5 turns and grows RAM until the shell dies.
- Verdict: the TQ2_0 + --ple binary is not sane. Gates stopped on user
  order. Cause not proven. console::readline_simple (:1047) fires
  GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0) at EOF (:1054) and the
  completion turn loop (:807/:829) keeps iterating with a non-empty
  buffer. Diagnosis only, no fix coded.
F17 Vulkan TP controlled verdict (2026-11-24): llama-bench, healthy instrument
Qwen3.6-27B-Q6_K (20.97 GiB), same exe, same harness (16 validation-layer lines
in both logs), -ngl 99 -fa on -p 512 -n 128 -r 3:
- -sm tensor: pp512 466.52, tg128 6.83
- -sm layer:  pp512 919.79, tg128 18.44
=> In-band: tensor pays 0.51x pp and 0.37x tg against layer. The Phase-1
   cross-device staging in ggml_backend_vk_cpy_tensor_async (:13766) is speed-
   negative: it drains the src device and waits a fence per copy, so every
   AllReduce still stalls both queues. Host staging cannot be fast; only a
   GPU-side semaphore chain (no CPU drain) can. Recorded, not coded.

F18 Vulkan TP external semaphore verdict (2026-11-24): llama-bench and
llama-completion, gated by GGML_VK_AR_EXT_SEMA + GGML_VK_AR_MODE (default OFF):
- Timeline payload chain (mode 1-3): waits on an imported timeline payload never
  become satisfied on this ANIME B70 driver. Mode 1 (both waits dropped, signals
  kept) advances pp512 2847 / tg128 16.19; mode 2 and mode 3 both stall 240 s.
- Binary payload chain (mode 4): exported + imported binary semaphores, value 0.
  Advances with both waits live.
  - gemma-4-E4B-it-Q4_0: pp512 2436.45 / tg128 17.17 vs fallback 1675.91 / 13.71.
  - Qwen3.8-27B-UD-Q4_K_XL:  pp512 914.06 / tg128 10.01 vs fallback  607.68 /  8.35.
  - Zero validation hits on gemma; only the pre-existing WorkgroupMemory noise
    on the 27B.
- Text verdict, same greedy prompt both legs, Qwen3.8-27B-UD-Q4_K_XL: mode 4
  reasons 31 tokens; the stock allreduce_fallback leg ends on the first token
  (eval 0.00 ms / 1 runs, graphs reused 0). Fallback is not sane on this
  instrument; mode 4 is the leg that answers.
=> Driver theory: imported timeline handles act as a creation-time snapshot, so
   timeline waits read 0 forever. Binary waits share payload and work.

F19 TP matrix verdict (2026-11-25): llama-bench sweep, driver tp-matrix.ps1,
-ngl 99 -fa on, -r 2, caps 200 s, ctx lever via -p (bench has no -c:
n_ctx = n_prompt + n_gen), instrument gemma-4-E4B-it-Q4_0 (4.79 GiB):
- Vulkan mode 4 ext-sema, -sm layer: ctx 0 pp 6913.26 / tg 75.21; 8k
  pp 3686.77 / tg 69.98; 64k pp 663.20 / tg 84.08 (405 s before the cap rose).
  Same ctx, stock allreduce_fallback: hang / exit=1 at 92 s / hang at 200 s.
- Vulkan -sm tensor (out of the checklist now): mode 4 ctx 0 pp 2845.22 /
  tg 17.14, 8k pp 2158.85 / tg 16.62, 64k SIGTERM at 900 s. Fallback hangs at
  every ctx. Mode 0 hangs; modes 2 and 3 exit=1 with an empty table; mode 1
  prints the pp row then exit=1.
- agentai SYCL: layer ctx 0 3776.19 / 94.09, 8k 3548.74 / 94.12, 64k
  2849.96 / 93.47. GGML_SYCL_TP_NO_COMM=1: 3725.89 / 91.55, 3579.21 / 88.85,
  2846.19 / 92.66. tensor: ctx 0 1218.32 / 34.94, 8k 1086.75 / 32.45, 64k
  hangs with both knobs.
- 3nary-sycl (the .local/3nary-sycl build): layer ctx 0 1470.05 / 89.14, 8k
  1463.62 / 92.85, 64k 1290.26 / 90.97. tensor crashes at every ctx:
  ggml.c:1829 GGML_ASSERT(obj_new). A later pass on .local/llama-sycl runs
  that same split fine (pp8192 1765.08 / tg128 34.09), so the two 3nary
  builds differ on that fault.
- TQ2_0-noPLE: llama-bench on both agentai benches refuses the load
  ("failed to load model", 0.7-0.9 s, no deeper text) while llama-completion
  loads it. Bench load path for that quant stays unproven.
=> Verdict: cross-device sync is fixed for layer splits to ctx 8k on both
   backends; tensor splits live to 8k on SYCL and die at 64k everywhere.

F20 Full-configuration pass (2026-11-26): three user result files
(3nary-sycl, agenti-sycl, agenti-vulkan), -p 8192 / 65536 plus tg128 rows:
- The Vulkan table carries no sm column, and llama-bench prints that field
  only when split_mode differs from the default (llama-bench.cpp:2038,
  default layer at :402). So those Vulkan numbers are the layer split at
  default -sm, validation layers ON; the ext-sema tensor route is unmeasured
  there and F19 keeps the only tensor verdict.
- Ranking on Qwen3.8-27B-UD-Q4_K_XL (16.34 GiB): Vulkan layer
  pp8192 995.61 / pp65536 286.03 / tg128 23.44; SYCL layer (both forks)
  800.92 / 655.90 / 21.93 and 792.58 / 655.28 / 21.72; SYCL tensor
  516.10 / 489.71 / 17.19 and 493.38 / 470.84 / 17.44.
- Ranking on gemma (4.79 GiB): SYCL layer 3617.17 / 2824.89 / 83.57 and
  3557.95 / 2829.67 / 95.26; SYCL tensor 1765.08 / 1584.82 / 34.09 and
  1855.65 / 1661.24 / 35.61; Vulkan layer 2801.43 / 568.46 / 73.21.
- Cross-read: Vulkan wins qwen27 decode (23.44 vs 21.72) and loses gemma
  decode by 22 t/s. Vulkan 64k prefill is the outlier on both models: 2.3x
  and 5x behind the SYCL layer leg. SYCL tensor pays 0.52x pp and 0.37x tg
  against its own layer leg. qwen4exp A3B Q8_0 (85.64 GiB) has only its
  layer pp8192 row (10.45 t/s): its tensor rows never landed, so that
  tensor split hangs there too. The agentai async-comm hook pays off in
  gemma decode (95.26 vs 83.57), not in prefill (3557 vs 3617).
- Vulkan validation triple, checked out: VUID-RuntimeSpirv
  -workgroupMemoryExplicitLayout16BitAccess-10757, VUID
  -VkShaderModuleCreateInfo-pCode-08740 (capability
  WorkgroupMemoryExplicitLayoutKHR and ...16BitAccessKHR), and -08742
  (extension SPV_KHR_workgroup_memory_explicit_layout). Fires for two
  shader modules per device (%372 and %898) where decode pipelines get
  compiled, cut off at duplicate_message_limit 10.
- Legality proof: ggml-vulkan.cpp requests no explicit-layout device
  extension (the only one pushed is VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES
  at :4679) and chains no VkPhysicalDeviceWorkgroupMemoryExplicitLayout
  FeaturesKHR in the feature query (:4654) or the device create (:5373).
  So the glslang-emitted SPIR-V declares a capability the backend never
  satisfies: stock shader noise, advisory on this ANIME driver (every row
  landed), and the reason stdout needs filtering when a table is parsed.

F21 Vulkan tensor 64k stall root-cause (2026-11-27): the mode-4 stall is a lost
binary-semaphore signal, not a cap artifact and not queue depth.
- Repro: -sm tensor -p 65536 -r 2 (warmup + 2 measured passes). Last stderr
  progress is "prompt run 2/2", stdout empty, both GPUs idle in Task Manager
  while the process lives, SIGTERM only, no validation output.
- The -r 1 and -r 2 --no-warmup legs pass (678-681 t/s pp, 15.9-16.9 t/s tg),
  so the fault is cumulative handoff count, not the pass boundary.
- Ring test: GGML_VK_AR_RING=1 serializes every allreduce (src waits the free
  edge before each copy, one handoff in flight, no double-signal possible).
  With GGML_VK_AR_DEBUG the pair build logs ring=1, 2 pairs (both directions),
  and copies run to idx 26291 per pair (~78,900 handoffs across 3 passes)
  before the same stall. Depth is ruled out.
- SYCL tensor 64k is fine: -r 1 1282/24.21, -r 2 1530.66/35.10 at 163 s. The
  matrix "hang" there was the 200 s cap on a ~190 s run, out=0 because the bench
  prints nothing until a test completes.
- The low-load alternation (16% with spikes) during prefill is the handshake
  cost: both GPUs park at each allreduce while the partial moves through host
  staging. That is the 678 vs 1530 t/s gap against SYCL tensor.
=> Verdict: mode 4 is driver-bound on this ANIME B70 build. Keep it gated
   default-OFF. Tensor 64k grades at -r 1 only. No backend fix without giving
   up the cross-device handshake.

F22 ext-sema route corrupts TQ3_0 text (2026-11-27): user ran llama-cli with
GGML_VK_AR_EXT_SEMA=1 + GGML_VK_AR_MODE=1, -sm layer, TQ3_0 Coder-L: CJK
confetti output. Mode 1 is a bisection probe that drops both waits, so the
staging copies race by design; it was never a usable mode. Regrade with
greedy llama-completion, same model, -c 8192, truth table:
- stock (no EXT_SEMA): coherent ("The answer is Paris"), 9.04 t/s.
- EXT_SEMA + MODE=1, after the gate fix (modes != 4 fall back to stock): coherent.
- EXT_SEMA + MODE=4, ring 4 and ring 1, layer split: garbage both depths.
- EXT_SEMA + MODE=4, ring 4, tensor split on the same TQ3_0 model: EOS at token 1.
- EXT_SEMA + MODE=4, ring 4, tensor split on Qwen3.8-27B Q4_K_XL: coherent, still
  the only route-correct config.
- Layer-split crossings are small and few (pairs of 4 KB / 80 KB / 800 KB, ~1 copy
  per step, 3 pairs built lazily across the run), unlike tensor 5 MiB partials.
=> Verdict: the route silently corrupts data outside its one proven config; the
   speed rows in F19 never checked text. Route stays gated default-OFF and must
   not be enabled for TQ models. Candidate cause to chase later: lazy pair
   rebuild mid-run (new pair size destroys the old pair's semaphores) plus
   imported-handle memory visibility on this driver.

F23 MTP draft on Flash-Next-Gyro-L is a small net win (2026-11-29): A/B on
build-sycl llama-cli, TQ3_0-noPLE Gyro L + PLE IQ4_NL, -c 32768, -fa on,
-sm layer, -lm none, greedy, 15028-token prompt, -n 512, 8080 model
unloaded first, foreground runs (see README benchmark discipline):
- plain:  pp 242.24 / tg 21.28 tok/s (46.99 ms/token)
- draft-mtp (mtp-Qwen3.8-Flash-Next-draft.gguf, 2.51 GB):
  pp 261.24 / tg 23.64 tok/s (42.30 ms/token)
- draft acceptance 0.594 greedy (326/549), mean len 2.77. Service log at
  temp 0.85 showed 0.551 / mean 2.65 over 6198 tokens.
=> Verdict: +11% tg at mean len ~2.7; keep MTP on. The draft is far from
   free: ideal speedup for mean 2.77 is ~1.4x, observed 1.11x, so the
   draft+verify step costs roughly 1.6x a plain decode step. With the 50 GB
   TQ3_0 + 27 GB PLE decode bandwidth-bound, the lever is draft length
   (server uses 4): cutting to 2-3 lowers the per-step cost and trades
   accepted tokens; worth a follow-up A/B at --spec-draft-n-max 2/3 before
   touching anything else. Production tg at 86k ctx position was 12.9 tok/s
   with draft vs 21.3 at 15k without - both effects (long position, draft)
   mix in the service log; trust only same-length comparisons.

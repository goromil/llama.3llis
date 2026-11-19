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

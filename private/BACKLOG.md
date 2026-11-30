# BACKLOG.md - open items (agentai fork)

Format: what / why / how to execute / exit criteria / status.

## B1. build-nv / build-gtx template parity

- What: nv and gtx scripts lack -OpenSSL/-OpenSSLRoot handling of the
  sycl/vulkan template (nv hardcodes LLAMA_OPENSSL=ON; no OpenSSLRoot
  option). vulkan and sycl match the template.
- Why: user asked all build-*.ps1 to share common template + options.
- How: diff build-nv.ps1 build-gtx.ps1 against build-sycl.ps1 helper
  blocks; port missing option handling into nv+gtx.
- Exit criteria: both accept -OpenSSL:$false and -InstallOnly/-Clean/
  -Portable with same flow; builds still pass.
- Status: open (not started; nv/gtx builds not exercised on this machine
  today).

## B2. refresh ~\.local\llama-vulkan with cl-built binaries

- What: portable dir still holds legacy icx-built binaries (locked dll
  seen, F3). New cl-built binaries sit in build-vulkan\bin.
- Why: run-llama-vulkan.ps1 prefers the portable dir first; stale icx
  binaries may shadow the fresh build.
- How: after the holding process is stopped (user-owned service),
  rerun: .\build-vulkan.ps1 -Portable
- Exit criteria: ggml-vulkan.dll there dated newer than the build.
- Status: open (blocked by F3 lock).

## B3. run-llama-vulkan smoke

- What: no smoke run yet for the cl-built vulkan binaries.
- Why: prove GPU decode works before the portable refresh ships.
- How: pick a small gguf on E:\DataVolume or models\; run cli -ngl 99
  -v via run-llama-vulkan.ps1 (in-tree build-vulkan\bin preferred until
  B2 clears).
- Exit criteria: Vulkan device listed, tokens generated.
- Status: open.

## B4. tg_3s print cadence

- What: print_timings_tg prints every 3s+ per slot; verbosity 4 service
  spams ~4 lines/12s per active slot (seen in macube log).
- Why: fine for now; only flag if cadence must change with server flags.
- How: none yet.
- Exit criteria: user confirms cadence acceptable or requests flag.
- Update 11-29 DONE: ported 3nary e78fe1b51 1:1 - TIMINGS_PRINT_CHANGE
  gate (10%) on print_timings_tg and print_timings_pp, fields reset in
  server_slot::reset(). Also split audit_ckpt: ok lines downgraded to
  SLT_INF (verb >=3), DRIFT stays SLT_WRN. Build-vulkan green. The bare
  empty lines in llama.log are NOT from common/log.cpp (print is verbatim,
  LOG_TMPL queues nothing when blocked); they come from call sites passing
  bare "\n" plus the launcher's chunk-prefix wrapper.
- Update 11-29 (2) ROOT CAUSE of the blank line after EVERY llama.log
  entry: router mode. server-models.cpp read_output kept the child's CRLF
  terminator inside the forwarded line; the router's text-mode stdout then
  re-encoded the embedded LF as another CRLF (pwsh 1>> passes bytes
  unchanged). The [%5d] prefix in llama.log is the child's port, not a
  pid. Fix: strip the child's trailing '\r' before appending our own '\n'.
  Verified end-to-end with the vocab-gguf router test through the pwsh
  task chain: CR=14 LF=14, zero CRLF-CRLF doubles. The few remaining
  [port]-prefixed blank lines are the child's own section separators.
- Update 11-29 (3): audit ok lines still flooded at service verb 3 (INF
  threshold), so downgraded to SLT_DBG (visible only at verb >=5); DRIFT
  stays SLT_WRN. Verified in live log after user rebuild.
- Status: closed.

## B5. Review + port 3nary's adaptive KV ctx (added 11-15, ACTIVE)

- What: port llama.3nary's adaptive-ctx work (runtime in-place KV cache
  resize + fit settle + start-small) into THIS fork, after reviewing the
  source record first. Do not lose the plan.
- Why: this fork has none of it (grep: only the adaptive-p sampler +
  adaptive_target/decay fields; no -actx, no memory resize). The user
  wants one tree that adapts the KV context to memory at runtime on
  this box.
- How (RECON FIRST, then port in commit order):
  Source inventory (C:\Users\admin\source\ai\llama.3nary):
  - committed hunks, oldest first:
    * 6a30f9157 server : end only the failing slot at the KV wall
    * db5cf4d80 fit  : opt-in -fitm grow (superseded later by B19)
    * 1011b639d fit  : tensor-mode ctx fitting via real measurement
    * 9c8772ed8 llama: adaptive ctx, in-place runtime resize (core)
    * 5b8aa1fad llama: regrow copies KV rows on device via
      ggml_backend_tensor_copy between row-limited views (kills the
      host round trip)
    * 2822ce088 server: try_shrink_ctx_idle pre-check - count retained
      slot KV (slot.prompt.n_tokens()) and skip while it does not fit
      the base floor (silent skip, one attempt per idle period)
    * c9c4e20f1 common : settle over-budget ctx (B19) + two-pass joint
      grow (B20, fit.cpp only, dense-only hp_nex guard, byte-identical
      off) + tensor draft fit
  - working-tree refinements past HEAD (11-06): -actx half/full start
    small (min = --adaptive-ctx-min, else -c, else 8192, capped 65536;
    --adaptive-ctx-max is the runtime grow ceiling only); B22 pre-check
    in llama_init_from_model (draft arch + null tok_embd/output + null
    ctx_other -> one WARN + nullptr, no throw; ctor throw stays as
    defense). NOTE: the 3nary tree also carries pending DSV4.1 edits
    (llama-kv-cache*, llama-memory-*, hybrid-idx new files,
    src/CMakeLists, ggml-sycl) - separate the adaptive-ctx hunks from
    that DSV41 noise while reading.
  - flag family + semantics (anchors in 3nary):
    * -actx/--adaptive-ctx none|half|full (default none),
      --adaptive-ctx-min/-max/-idle (idle default 30 s, 0 = grow-only);
      enum common_adaptive_ctx_mode at common/common.h:442,
      arg registration common/arg.cpp:2904
    * privilege rule: adaptive ctx is always privileged - an
      over-budget explicit ctx settles DOWN into the free memory of
      the weight placement instead of aborting (common/fit.cpp:498-508
      split impl, :873-874 tensor impl); grow ceiling = training ctx
      total or explicit --adaptive-ctx-max
    * shrink target = BASE, not the auto-min: n_slot_floor =
      n_ctx_base / (unified ? 1 : n_seq_max); resolved-params log
      "adaptive ctx: mode=... base=... max=... idle=..." (server-context
      cpp:1122-1136)
    * server anchors: try_grow_ctx (:1679), try_shrink_ctx_idle (:1740),
      idle trigger (:2917-2929), task-start grow-before-reject (:3318
      / :3334), decode-wall grow-then-DECODE_RETRY (:3871); both
      triggers sit between decodes (no graph in flight); grow ctx_dft
      too, rollback both via resize(old) on draft failure; on success
      update n_ctx_slot + all slot.n_ctx
    * core anchors: llama_memory_i::resize virtual default false
      (llama-memory.h, precedent get_cell_usage :107); llama_kv_cells
      keep-existing resize (append empty cells); llama_kv_cache ctor
      restructure to per-(layer, buft) ggml ctx + buffer so the old
      buffer frees right after each layer's D2D (peak = old total +
      one layer K+V); resize per-layer alloc -> row copy -> free old
      -> swap k/v + rebuild k_stream/v_stream views + re-point shared-
      layer entries; clamp v_heads; no_alloc path; false if
      other != nullptr; llama_memory_hybrid::resize = mem_attn only
      (mem_recr is n_ctx-independent); ctx-level API mirrors the
      n_ctx_seq derivation in llama-context.cpp:376-392
  - design/record docs to review at source:
    llama.3nary/private/DESIGN-adaptive-fit.md, FINDINGS F31/F33/F34/
    F35/F40, BACKLOG B15/B17/B19/B20/B22.
  - port staging (this fork, oldest first, rebuild green after each
    stage): (1) core resize API -> (2) server flag family + triggers +
    shrink pre-check -> (3) fit settle + grow ceiling + tensor draft
    fit + B20 two-pass -> (4) start-small resolution (common ctor +
    fit bounds, fit-params mirror, arg help, server README) ->
    (5) B22 pre-check. Map each hunk against the agentai counterparts
    (this fork's fit.cpp/server-context.cpp diverged; line anchors are
    3nary's, re-locate here). Rebuild must pass BOTH build-vulkan (cl)
    and build-sycl (icx) recipes here.
- Exit criteria: tests/test-context-resize.cpp (port from 3nary,
  it exists there) green; E2E gates per F35: first successful in-place
  shrink + grow content-verified (passcode survives across resize),
  over-cap clean EXCEED_CONTEXT_SIZE with server still serving, idle
  shrink respects retained KV; record the 27B-scale regrow timing (the
  standing box cycle is 262144 <-> 163840 = 98304 rows x ~27.5 KB/token
  = ~2.65 GiB on-device copy per direction); committed here with the
  Assisted-by trailer.
- Status: OPEN (recon not run; do not start before recon per this item).

## B6. Keep the 20 GB retention transient under budget (added 11-15)

- What: at prompt entry the server transiently holds popped-old cache entry
  + live slot checkpoint chain + new state vector + a SECOND copy of the
  chain, ~13.5 GiB pure (18-20 GB decimal), and stalls scheduling for the
  swap (37.2 s seen). See FINDINGS F5.
- Why: user's machine went laggy and the UI froze; the transient blows past
  the 8 GiB --cache-ram budget because slot-side checkpoints are not counted.
- How: knobs first, in this order, on the user's preset (Models-plus.presets.ini
  takes LLAMA_ARG_* keys; start line carries only -fit on today):
  1. --cache-ram 2048 (or 0 to disable)
  2. -ctxcp 4..8 (each checkpoint is a 112.571 MiB fixed slab on this arch)
  3. -cms 32768 (fewer, farther-spaced checkpoints; grows re-prompt cost)
  Then, only if the user approves a code change (small-scope candidates):
  A. move not copy at server_prompt_cache::alloc push_back (const-ref
     param -> by-value/std::move; saves the duplicate chain)
  B. count slot-side checkpoints in the accounting so the transient fits
  C. evict the slot's chain after cache re-adoption
- Exit criteria: a reproducible long chat (>=100k tok slot) where working
  set + peak stays under budget and no "prompt cache update took" over
  ~100 ms; UI responsive through the swap.
- Status: PARTIALLY DONE 11-16 (code side A+B applied, see F6; both recipes
  green; runtime gate for the aliasing half RUNS GREEN on real hardware -
  qwen35 dense gguf through test-recurrent-state-rollback, CPU, both fills).
  Open parts: E2E repro gate for the budget half (live service runs the
  patched binaries; needs the long >=100k tok chat, watch "prompt cache
  update took" and total RAM staying under --cache-ram). The commit landed
  11-17 as 636f393ad (not pushed).
  Knobs not applied - macube config stays read-only on this side.

## B7. qwen4exp -sm tensor end-to-end gate (added 11-16)

- What: prove the meta tensor-parallel path runs for qwen4exp (MoE +
  trellis quants) on 2x Arc B70 Vulkan without the meta subgraph-rebuild AV
  (see F7). Four hunks stacked (max_subgraphs alloc bound +
  handle_bin_bcast + arch exclusion + host-view pass-through guards).
- Why: the AV was Vulkan-execution-path-specific (CPU-only gate -ngl 0
  succeeded); the fault is a genuine ordering bug in
  ggml_backend_meta_graph_compute, not a race.
- How: run build-vulkan\bin\llama-cli.exe -m <noPLE gguf> --ple
  <PLE gguf> -sm tensor -fit on -ngl 99 -fa on --jinja -c 16384 -ctk q8_0
  -ctv q8_0 -lv 4 -n 48 --temp 0 --seed 42, feeding an interactive prompt.
- Exit criteria: prompt + >=48-token coherent generation, no AV / no :537,
  graphs reused > 1 across prompt+decode steps.
- Status: COMMITTED 11-17 as 97e230c8f "llama : fix tensor split for
  qwen4exp" (21 insertions / 7 deletions, ggml/src/ggml-backend-meta.cpp +
  src/llama-arch.cpp, Assisted-by: OpenCode, not pushed), atop 636f393ad.
  Gates green with all four hunks: static FULL test-llama-archs 499/499
  incl qwen4exp|Meta|MoE OK 1.23e-07 (fixture-full3.log); shared ctest -L
  main 40/40 exit 0 in 30.62 s (ctest-vk3.log); real-model gate prefill 62
  tok + eval 16 tok, graphs reused = 15, no ASSERT / no AV
  (gate-hunkD6.log). llama-cli exit 253 there is the interactive stdin-EOF
  exit, not a crash; the only abort match is the expected -fit WARN
  (llama_params_fit declines SPLIT_MODE_TENSOR).
  Measurement caveat: run-gate-vk.ps1 prints the Tee pipeline's $?, not
  llama-cli's, and the harness also swallows node's console output, so
  trust Temp/opencode/run-gate-node.mjs logs (stdio written at the OS
  level), never its echoed RC. test-thread-safety's 0xc0000409 in
  ctest-vk2.log was GPU contention - it passes standalone and in ctest-vk3.
  Open parts: refreshing the live 8080 SYCL server (user-driven build-sycl
  -Clean + -Portable; build-sycl incremental is blocked, relocated tree) +
  a longer forced run if the exact 48 tokens must be seen past EOS.

## B8. spec-decode sub-batch abort under >=2 streams (added 11-16)

- What: server aborts with "init_batch: failed to prepare attention ubatches"
  (llama-memory-hybrid.cpp:114) during spec-decode when the KV budget is
  exhausted and slot.spec_i_batch spans a later sub-batch. Upstream territory
  (#24840).
- Why: post_decode throws at server-context.cpp:3855-3869 when a slot's
  speculative batch index points past the shrunk n_batch; the KV-exhausted
  retry shrinks n_batch while spec_i_batch still indexes later sub-batches.
- How: not yet chosen. Two candidates: (A) minimal post_decode tolerance so
  a later-sub-batch spec_i_batch is clamped/skipped instead of throwing, or
  (B) operational KV-budget mitigation so n_batch never shrinks below the
  speculative span. Both need the diagnosis re-located against this fork.
- Exit criteria: a 2-stream + spec-decode run that hits the KV wall without
  aborting, both slots decoding.
- Status: OPEN - diagnosis present (#24840), fix NOT picked. Requires the
  user's decision before coding (per AGENTS: guide, don't solve; confirm
  comprehension first).

## B9. Land the UI asset provisioning hunks (added 11-19)

- What: scripts/ui-assets.cmake carries the fix uncommitted (+70 / -23):
  required-asset predicate split out (ui_missing_assets), bounded walk back
  over build bumps before `latest` (version_candidates), extracted tree
  validated BEFORE the stamp with DIST_DIR wiped on refusal, and the
  no-assets fallback naming the offline escape (release archive ->
  tools/ui/dist).
- Why: a fresh clone cannot configure today. Build number 11383 asks the
  bucket for b11383 (tools/ui/CMakeLists.txt:26-27), which is 404; the old
  candidate list fell to `latest`, a newer skewed tree with no
  bundle[hash].js/.css and no workbox[hash].js, and died at embedding time.
  The user's rule is that builds work with ZERO env-var setting, so HF_UI_VERSION
  is not an acceptable fix. See FINDINGS F8.
- How: dedupe decided 11-19 (user): `version_candidates` now guards the
  trailing append with `if(NOT "latest" IN_LIST cands)`, so an explicit
  HF_VERSION=latest asks once. Then one hunk, ui-assets.cmake only.
- Exit criteria: the two `cmake -P` gates in RUNBOOK "UI asset
  provisioning gates" reproduce from the committed file (b11383 -> resolved
  b11382 + stamp ggml-org/llama-ui|b11383 + 70 assets; latest -> refused
  on the three names + 0 assets + no stamp), .\build-vulkan.ps1 incremental
  green with nothing set in the shell, docs say so in FINDINGS/NOTES/RUNBOOK.
- Also owed here: DONE 11-19 - wiped the untracked `$binDir/` droppings at
  repo root (my single-quoted-path probe tree, 96 files + dist.tar.gz + stamp
  keyed "ggml-org/llama-ui|$version") on the user's confirmation.
- Status: COMMITTED 11-19 - 1de4a7898 (ui-assets.cmake alone), on the user's
  approval. Never pushed. The Hadamard hunks landed beside it as 171554453
  (src/llama-model-saver.cpp) and 2dc7514b9 (src/llama-graph.cpp +
  tests/test-llama-archs.cpp).

## B10. Name the tensor in the split block-alignment guard (added 11-20)

- What: the three leaves
  `GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0)` in
  ggml/src/ggml-backend-meta.cpp (:1366 memset, :1467 set, :1595 get) die as
  an opaque assert with no tensor named. Replace each with
  `ggml_backend_meta_check_split_ne(tensor, ne, blck_size)`: GGML_LOG_ERROR of
  tensor name + extent + type name + block size, then GGML_ABORT.
- Why: user wants the name in the log and the caller stopped on its own terms.
  llama-cli fails and exits; llama-server loses only the worker, the router
  keeps serving, and the next prompt spawns a fresh worker (user, 11-20).
  Note the assert was never debug-only here: ggml/include/ggml.h:288 routes
  GGML_ASSERT to GGML_ABORT unconditionally, ggml/src/ggml.c:257 prints
  file:line. So the guard adds the name, it does not change gating.
- How: incremental build, then `-sm tensor` under `-v` on a tensor whose split
  extent is not a multiple of `ggml_blck_size(type)`. Read the error line out of
  the live-server transcript over POST, not from a CLI exit code (auth header
  `Authorization: <43 A + '='>`, one request at a time, `--max-time` 900+).
- Exit criteria: the log names the tensor and its extent; llama-cli exits
  non-zero; the router still answers `/v1/models` and the next POST loads a new
  worker.
- Status: CODE LANDED (helper + 3 call sites), NOT COMPILED, GATE NOT RUN.
  Open: whether the router really respawns a worker after an abort that lands
  mid-decode, rather than after a failed load. Only the failed-load case is
  proven (500 + other ids fine).

## B11. Diff the SPLIT_STATE dump for a failing id against a healthy one (added 11-20)

- What: F10 pins the fault to the AXIS_0 stitch of the vocab-split logits and
  leaves the failing leg unnamed: slice extents, the 2d copy-out at
  ggml_backend_meta_buffer_get_tensor (:1593-1608), or the reduce at
  allreduce_fallback (:2347-2459). Any fix written before that is known is
  unverifiable, so hold the code and get the datum.
- Why: GGML_META_DEBUG (:452-453) prints per-node axis, extents and segment
  counts at :1170, which is the only instrument that can say which extent is
  wrong without touching the tree.
- How: bounded runs under build-vulkan\bin, in sequence, after unloading the
  live 8080. Set $env:GGML_META_DEBUG=1 in the parent and the caprun runner
  inherits it (node spawn with no env option), and add -lv so the GGML_LOG_DEBUG
  line survives. Keep only the lines matching output.weight and the logits node
  so the dump stays capped: TQ2_0-noPLE -sm tensor (failing) against
  Qwen3.6-27B-tp-Q6_K -sm tensor (healthy, answers Paris. at 8.16 decode t/s),
  then a line-for-line delta.
- Exit criteria: two dumps and one differing extent named, or the dumps agree
  and the fault moves off the stitch, which retires F10 top suspect.
- Status: DONE 11-20 - dumps landed. Head line byte-identical across failing and
  healthy, so the vocab-split suspect retired; the differing extent is the
  Hadamard sign window, named in F12. Cap the stdout, kill the child, and clear
  the temp logs after each run.

## B12. Window the MIRRORED src of an elementwise op at its slice offset (added 11-20)

- What: F12 names the fault. node_106 and its per-layer siblings get
  simple_tensor(signs, j) at full width while their result is split 256/384, so the
  read starts at element 0 on every device instead of at the slice offset. The fix
  is a per-device view into the local replicated copy: ne[axis] = slice extent,
  view_offs = prefix * nb[axis].
- Why in the meta device: init_tensor_impl (:1296-1303) is where srcs become local
  tensors, and it already builds offset views for view_src (:1251-1268), so the
  pattern is established there. Re-deriving the condition locally (op is elementwise
  AND src[i] is MIRRORED AND src[j] splits on axis A AND src[i]->ne[A] ==
  src[j]->ne[A] != slice extent) needs no new split state and no new op, and the
  scalar and length-1 cases keep their current behavior because their extent is 1.
- How NOT yet: the change touches the shared meta device, so it is a design the user
  must own first. Ask before landing it: (a) is the window the intended semantics of
  MIRRORED in an elementwise op, or should the graph stop asking for a full-width
  replicated operand on a split axis (llama_mul_mat_hadamard in src/llama-graph.cpp
  :1518-1624 emitting a sliced view per the split it knows); (b) which ops get the
  window, MUL only or the whole handle_bin_bcast family; (c) whether MUL_MAT src1 is
  exempt, since a K-split weight needs the FULL activations, so the window must not
  apply there.
- Exit criteria: run -sm tensor on TQ2_0-noPLE and get a real answer (Paris.), then
  recheck -sm layer, -sm tensor -dev Vulkan0, and Qwen3.6-27B-Q6_K -sm tensor to
  confirm no regression, in sequence, after unloading the live 8080.
- Status: NOT APPROVED. Hold the code until the user answers (a) and (c).

## B13. Read the Vulkan TQ2_0 pipeline registration delta before the port (ran 11-21, added 11-20)

- What: F13 closes the CPU side. The remaining unread slice of the owed review is
  ggml/src/ggml-vulkan/ggml-vulkan.cpp: the fork's TQ2_0 sites at :2291 (type list),
  :2428 (tc_mmq_k pick), :3188/:3229/:3301 (mul_mat_vec f32/f16/id pipelines), :3384
  (dequant), :3426/:3468 (get_rows, get_rows_f32), :5826/:5906/:6009 (support queries),
  :15927/:16046 (op-support tables) - against 3nary, where F11-era notes already graded
  the shaders as verbatim and the registration as a structural fork rewrite.
- Why: the port target is Vulkan from scratch, so the port has to land on the fork's
  registration shape, not on 3nary's. Reading the delta first is what makes the port
  reviewable instead of guesswork.
- How: same bounded compare tools (fextract.js for whole functions, tw.js for windows),
  fork vs 3nary, no model runs needed for this slice.
- Exit criteria: the registration delta named line by line, and whether TQ2_0 support
  queries (:5826/:5906/:6009, :15927/:16046) already answer "yes" for mul_mat so that a
  Hadamard TP port on Vulkan needs no new kernel at all.
- Status: DONE 11-21 - delta named in F14. TQ2_0 rides the unified
  pipeline_matmul map, the vec/dequant/get_rows pipelines are verbatim, and both
  op-support tables accept TQ2_0, so the Vulkan half of the repair is a no-new
  shader port.

## B14. Port the event-chained allreduce to SYCL; gate SYCL 2-dev TP speed (added 11-23)

- What: F15 names the last backend with the TP-speed bug: SYCL comm. Replace
  the both-queue drain + 2x blocking `dev2dev_memcpy` in the F16 and FP32
  small paths (:7114-7172) with a GPU-side event chain: D2H event on the
  producer queue, H2D on the consumer queue via depends_on, add kernel
  in-order after. Persistent pageable host staging (host0 for tensor[1]->tmp0,
  host1 for tensor[0]->tmp1, 4*nelem bytes each, grown with buf_nelem), plus
  per-host read-done events in the comm context. L0 mode keeps producer wait
  + legacy copy. BF16 path unchanged. 6 CPU waits per allreduce -> 0.
- Why: same class as the Vulkan fault F15 grades; the user asked for SYCL,
  CUDA and CPU beside Vulkan, immediately SYCL. CUDA and CPU verdicts came
  back clean, so SYCL is the only port left.
- How: targeted edits in ggml-sycl.cpp only (struct :7008, comm_free :7059,
  helper inserted before :7062, growth :7102, F16 :7120-7123, FP32 :7152-7159).
  dev2dev_memcpy untouched (shared call sites :805/:844/:3548).
- Exit criteria: a SYCL build dir exists (build-vulkan.ps1 is Vulkan-only;
  check what exists before any SYCL build), then `-sm tensor` on 2 Arc B70s
  beats the blocking baseline and answers Paris. on the qwen4exp TQ2_0
  instrument; `-sm layer` and Qwen3.6-27B-Q6_K `-sm tensor` show no
  regression.
- Status: 11-23 code landed, build-sycl green (ggml-sycl.dll relinked 11-23
  09:20 with ar_copy, no errors). Gate still deferred: Vulkan Phase-1 gate
  waits on VRAM contention (router respawn), and its Phase-2 (GPU-side
  semaphore, no src drain) waits on a measured Phase-1 gain.
- Update 11-23 SYCL closed: ocloc assert fixed by retiring the FP32 small
  comm path (small partials ride the meta butterfly). Async d2d
  cpy_tensor_async hook live: all-butterfly lifted 14.0->16.0 gen and
  8.7->10.7 prompt; default mode 15.8 / 10.30.
- Update 11-23 Vulkan gates STOPPED: TQ2_0 + --ple binary not sane, see
  FINDINGS F16. Phase-1 fix stays uncommitted, verdict inconclusive.
- Update 11-24 Vulkan in-band bench: tensor 6.83 tg / 466 pp vs layer 18.44
  tg / 920 pp on the healthy Q6_K. Phase-1 stays speed-negative. Phase-2
  (device-side semaphore chain) pending user authorization.
- Update 11-24 Vulkan external semaphore: timeline export/import route stalls
  waits (FINDINGS F18), binary route (mode 4) is capable. gemma 2436/17.17,
  Qwen3.8-27B 914/10.01 vs fallback 1676/13.71 and 608/8.35. Route not stalled:
  it advances with both waits live, answers the prompt, and beats the fallback
  on both instruments. Still default-OFF behind GGML_VK_AR_EXT_SEMA.
- Update 11-25 matrix pass (FINDINGS F19): layer splits green to ctx 8k on
  both backends with the route ON; tensor splits live to 8k on SYCL and die at
  64k on every leg; the stock fallback stalls cross-device at every ctx, so
  mode 4 is the only leg that answers. 3nary tensor fault: GGML_ASSERT(obj_new)
  at ggml.c:1829 on one .local build, fine on another. TQ2_0 will not load in
  llama-bench on either agentai fork.
- Update 11-26 full-configuration pass (FINDINGS F20): user's own sweep shows
  the same SYCL ranking, and the Vulkan file is default -sm layer with
  validation ON, so it grades no tensor leg. Vulkan 64k prefill is 2.3x-5x
  behind SYCL layer there. The WorkgroupMemory validation triple is stock
  shader legality (backend requests neither the ext nor the feature), so it is
  noise, not the TP diff. Ship decision still open: promote mode 4, or keep it
  gated default-OFF and report.
- Update 11-27 stall probe (FINDINGS F21): the tensor 64k stall is a lost
  binary-semaphore signal on this ANIME driver. R=1 serialized ring reproduces
  it after ~78,900 clean handoffs, so queue depth is ruled out; SYCL tensor 64k
  was only a cap artifact and passes. Route stays gated default-OFF; tensor
  64k grades at -r 1 only.
- Update 11-27 text regrade (FINDINGS F22): worse than stalled. The route
  silently corrupts TQ3_0 output in both split modes at ring 1 and 4; only
  27B + tensor + mode 4 grades coherent. Modes 0-3 now fall back to the stock
  path, so EXT_SEMA=1 with the wrong mode is safe. Do not enable the route for
  TQ models; do not ship. Open lead: lazy pair rebuild mid-run + imported-handle
  memory visibility on this driver.

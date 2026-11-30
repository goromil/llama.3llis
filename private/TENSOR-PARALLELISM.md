# TENSOR-PARALLELISM.md - the `-sm tensor` work (agentai fork)

In-depth report of every change made for the tensor parallelism option, with
evidence, root causes, and the current commit verdict. Read top to bottom;
sections are ordered by dependency, not by clock.

## What `-sm tensor` is here

`-sm tensor` / `LLAMA_SPLIT_MODE_TENSOR` is not "one model per device". llama
wraps the non-CPU devices into a single `Meta` backend
(`ggml/src/ggml-backend-meta.cpp`) and splits individual tensors across them.
Weights live in a meta buffer that maps to one slice per device
(`ggml_backend_meta_buffer_context.bufs`). Each op carries a
`ggml_backend_meta_split_state` (axis + per-device extents) computed lazily in
`ggml_backend_meta_get_split_state`. At compute time
`ggml_backend_meta_graph_compute` cuts the flat graph into per-device
subgraphs (`cgraph_config` slots), runs them, and interleaves reduce steps.

The arch gate deciding which arches may take this path is
`llm_arch_supports_sm_tensor()` (`src/llama-arch.cpp:1160+`), which returns
false for arches that are known not to work yet.

## Function of the mode

What `-sm tensor` is for: fit one copy of a model whose weights do not fit on
one device. Layer split (`-sm layer`) parks whole layers per device, so a
single oversized layer still needs the whole device; tensor split cuts the
weights themselves, so every device holds a slice of every weight and runs a
slice of every op, and the meta backend stitches the pieces with reduce steps
between subgraphs.

Entry points, in load order:
- Device list: `llama_prepare_model_devices` (`src/llama.cpp:158-219`). With
  an explicit `--device` list the Meta device wraps exactly those devices
  (:161-179); with no list it wraps every device whose buffer type is not the
  CPU one (:193-219, log line "skipping %s ... for tensor parallelism").
- Split layout: `llama_meta_device_get_split_state` (`src/llama-model.cpp:377`).
  A table of tensor-name regexes decides the axis per tensor - attention
  q/k/v/out, `ffn_up|gate|down(_exps)`, `output.weight`, the kv caches by head
  - plus a `rotation` field that shifts the rounding so slices stay even
  across heterogeneous layers. `MIRRORED` means "this tensor is whole on every
  device"; a real axis means "each device owns a slice along that axis".
- Arch gate: `llm_arch_supports_sm_tensor` (`src/llama-arch.cpp:1160+`);
  `src/llama-model.cpp:360-361` throws `LLAMA_SPLIT_MODE_TENSOR not
  implemented for architecture ...` when the gate says no.
- Op support: the Meta device reports an op as supported only if EVERY wrapped
  device supports it (`ggml_backend_meta_device_supports_op`,
  `ggml/src/ggml-backend-meta.cpp:154-159`). One weak device is enough to make
  the whole Meta device decline that op.

Known constraints, all enforced in code, not folklore:
- Flash-attn is REQUIRED, not merely preferred: `src/llama-context.cpp:4005-4013`
  turns `flash_attn_type` AUTO on, and refuses the run outright for anything
  other than ENABLED. A single device under tensor split only warns (:4014).
- `-fit on` does not work: `common/fit.cpp:183-184` throws
  `llama_params_fit is not implemented for SPLIT_MODE_TENSOR`, which
  `common_fit_params` reports as a warning and then leaves the params
  unfitted. Our gate log shows exactly this (the `fit` line, then a normal
  run), so `-fit on` is a no-noise no-op here, not a silent failure of the run.
- Backend sampling is off by design: `llama_context::set_sampler`
  (`src/llama-context.cpp:1402-1413`) drops the sampler before the offload
  test whenever `split_mode == LLAMA_SPLIT_MODE_TENSOR` and warns once,
  "backend sampling not supported with SPLIT_MODE_TENSOR; using CPU".
  That check is unconditional on the backend: Vulkan, SYCL, or the arch of the
  model cannot talk it out of that branch. See the next section for why this is
  a separate fallback from "unsupported samplers".

## Sampling fallbacks (two, independent)

`docs/speculative.md:213` reads "Unsupported samplers and device layouts fall
back to CPU sampling. Tensor split mode does not support backend sampling."
That is two different fallbacks in one sentence, and the second is NOT a
symptom of a Vulkan/SYCL/qwen4exp gap:

1. Unsupported sampler ops. Offloading needs `iface->backend_init` AND
   `iface->backend_apply` AND a non-empty chain (`src/llama-context.cpp:1415-1419`);
   a chain member without a backend implementation makes
   `llama_sampler_chain_backend_init` fail and the whole chain runs on CPU,
   warned as "sampler '%s' ... cannot be offloaded to the backend" (:1433-1443).
   The supported subset in `src/llama-sampler.cpp` is greedy, dist, top_k,
   top_p, min_p, temp, temp_ext, penalties, logit_bias; the rest carry
   `nullptr` there. This is per-sampler, and it happens under `-sm layer` too.
2. Tensor split mode. The device the sampler would be offloaded to is
   `model.dev_output()` (`src/llama-context.cpp:1422`), and under tensor split
   that is the Meta device. Running a sampler graph on meta buffers needs the
   logits sliced and reduced per step, which is not implemented, so llama
   declines by mode rather than by device. Nothing Vulkan- or SYCL-specific is
   involved; the same Vulkan device takes backend sampling happily under layer
   split.

So: qwen flash-attn layouts are not what puts our sampling on CPU under TP.
Our gate ran `--temp 0` without `--backend-sampling` anyway, so it sampled on
CPU by default under both modes; the TP branch only changes what would have
happened with an explicit opt-in.

## Changes (four hunks, two files, committed as `97e230c8f`)

### Hunk A - `ggml/src/ggml-backend-meta.cpp` alloc bound (:2275)

```
- for (size_t i = 0; i < n_subgraphs; i++) {
+ // allocate the high-water count, not n_subgraphs: a graph with fewer
+ // subgraphs resets this ctx, a later graph with more would read stale slots
+ for (size_t i = 0; i < backend_ctx->max_subgraphs; i++) {
      bcj.cgraphs[i].cgraph_main = ggml_new_graph_custom(...);
  }
```

Root cause. The alloc block at :2258 runs when
`max_nnodes_raised || n_subgraphs > backend_ctx->max_subgraphs`, and it
`ctx.reset(ggml_init(...))`s the whole arena, then allocates `cgraph_main`
only for `i < n_subgraphs`. The fill loop (:2289+) writes
`i_graph < n_subgraphs` of the CURRENT graph. A graph with fewer subgraphs
(e.g. the decode graph) resets the arena and reallocates only its own slots;
a later graph with more subgraphs (e.g. the 97-subgraph prefill) at the same
`n_nodes` does NOT re-reset, so slots beyond the previous high-water still
point into the discarded arena. Writing `cgraph_ij->n_nodes` (:2295, was
:2293) into that dangling pointer is the AV.

`backend_ctx->max_subgraphs` is the monotone high-water raised in that same
block (:2258), and `bcj.cgraphs.size() == max_nnodes >= max_subgraphs`, so the
bound is always in range; the aux graph/node arrays are already sized off
`max_subgraphs`. This makes every later fill bound covered by freshly
allocated slots.

Empirical proof before the fix (cdb, live attach on the AV):
- fault `ggml_backend_meta_graph_compute+0xcfc` = `mov dword ptr [r14+4], eax`
  = line :2293 `cgraph_ij->n_nodes = i_node_stop - i_node_start`;
- real `backend_ctx` = 0xc84a05d3f0 (from `dv`);
- slots 0..7 freshly allocated contiguous, spacing 0x4CA10 = 314064 B = one
  7184-node cgraph (`ggml_new_graph_custom` layout, `ggml.c:7604`);
- r14 = slot 96 = `first + 96*0x10` sat ~223 MiB BELOW the fresh block:
  stale, from a reset-away arena. `i_graph = 96` is a VALID index (last of
  97 subgraphs), not out-of-range.
- Not a race: no mutex/lock_guard/atomic anywhere in the file, and the other
  `server_queue` worker was idle in `worker_loop` at the fault instant.
  The bug is pure ordering.

### Hunk B - `ggml/src/ggml-backend-meta.cpp` generalized `handle_bin_bcast` (:548)

Upstream matched exactly one shape: src0 split on `axis`, src1 with
`ne[axis] == 1`, src1 MIRRORED. qwen4exp (MoE, PLE) hits the mirror of that
shape and the elementwise case where a replicated operand has the same full
extent as the split one, so `handle_generic` fell through to
`GGML_ASSERT(ret.axis != UNKNOWN)` (:537, was :542).

Now: any operand that is MIRRORED (replicated on every device) may pair with
an operand split along any axis, as long as the replicated one is either a
broadcast (`ne == 1`) or extent-equal along that axis; the result keeps the
split operand's state. The src2/ADD_ID tail and the src2 assert are untouched.

Semantics: under tensor split a MIRRORED operand exists in full on each
device, so an elementwise op between it and a sliced operand is locally
computable per device - which is exactly why the split state of the sliced
operand is the right answer.

PROVEN at graph construction on the real model: all `SPLIT_STATE` traces
resolve through `result_output` with no :537 assert, and the CPU-only gate
(`-ngl 0`) matches.

### Hunk C - `src/llama-arch.cpp` arch gate (:1171)

```
- case LLM_ARCH_QWEN4EXP:   // TODO: fix test-llama-archs
```

Removed from `llm_arch_supports_sm_tensor`, so qwen4exp is allowed to take
`-sm tensor`. Upstream excluded it deliberately with that TODO attached,
meaning "the fixture for it fails".

### Hunk D - `ggml/src/ggml-backend-meta.cpp` host-view pass-through (:2032, :2204)

```
- if (node->view_src != nullptr && node->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(node->view_src->buffer)) {
+ if (node->view_src != nullptr && ggml_backend_buffer_is_host(node->view_src->buffer)) {
```

Two sites in `ggml_backend_meta_graph_compute`: the per-backend node loop
(:2032, immediately above the FIXME comment at :2033) and the split loop
(:2204). The third lookalike, inside the delayed-branch skip at :2165, uses
`next->view_src` and was left alone.

Upstream exempts a node only when its `view_src` is a host STAGING LEAF
(`op == GGML_OP_NONE`). The culprit under qwen4exp is one line up in the same
family: `model.input_embed (reshaped)`, a RESHAPE VIEW of a host-side GET_ROWS
RESULT (`model.input_embed`, `Vulkan_Host`), which is not `GGML_OP_NONE` and so
fell through to `ggml_backend_meta_buffer_simple_tensor` and hit
`GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer))` (:476).

That is exactly what the FIXME at :2033 complains about ("its view seems to be
incorrectly added to the graph nodes"): the exemption was written for the leaf
case only. Dropping the `op` test exempts any host-backed view, so the node is
kept as-is in `bcj.nodes` instead of being asked for a per-device slice. A host
tensor is readable by every device, so the pass-through is the same answer for
a view as for its result.

Pinned with temporary instrumentation (since reverted): the assert fired from
the node loop, and the tensor dumped as
`tensor 'model.input_embed (reshaped)' op RESHAPE buffer 'Vulkan_Host'
view_src 'model.input_embed' op GET_ROWS buffer 'Vulkan_Host' offs 0`.

## Test coupling (why the verdict is what it is)

`tests/test-llama-archs.cpp`:
- :763-770 builds `device_config(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR)`
  from all non-CPU devices;
- :845 `if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llm_arch_supports_sm_tensor(arch))`
  - the tensor fixture only runs for arches the gate allows;
- :852 asserts `NMSE(logits_cpu, logits_dev) <= 1e-4`;
- roundtrip is SKIPPED for tensor configs (:861).

`test-llama-archs` is NOT registered on Windows shared builds
(`tests/CMakeLists.txt:155` `if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)`) because
`llm_arch_supports_sm_tensor` (`src/llama-arch.h:802`) has no `LLAMA_API`.
To run it here: a static tree (`BUILD_SHARED_LIBS=OFF`) built for the target
and run by hand. `-o/--out <dir>` is NOT a test run: it saves the generated
ggufs INSTEAD of running the backend loop (`:1003-1004`).

## Evidence ledger

| Evidence | What it proves | Confidence
|---|---|---
| `ctest -L main` on `build-vulkan` (49 registered, 40 labeled `main`) | 40/40 passed, exit 0, 30.62 s, with all four hunks in `ggml-base.dll` (`Temp/opencode/ctest-vk3.log`). Does NOT include the tensor fixture (not registered on shared builds). | high
| `test-llama-archs -a qwen4exp` on `build-vulkan-static` BEFORE hunk D | aborts `ggml-backend-meta.cpp:476: GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer))` on the `|qwen4exp|Meta|MoE|` row; B70 rows `OK (1.25e-07)`, CPU row `OK (0.00e+00)`. | high
| Same fixture run with upstream `handle_bin_bcast` restored | aborts the SAME WAY. So hunk B is not the culprit and the failure is PRE-EXISTING (upstream's TODO is honest). | high
| Culprit tensor (temporary instrumentation, since reverted): `tensor 'model.input_embed (reshaped)' op RESHAPE buffer 'Vulkan_Host' view_src 'model.input_embed' op GET_ROWS buffer 'Vulkan_Host' offs 0`, assert site `site=2049` = the node loop above the FIXME | pinned by hunk D: a RESHAPE view of a host GET_ROWS result, exempted only for `GGML_OP_NONE` leaves upstream. | high
| `test-llama-archs -a qwen4exp` on `build-vulkan-static` AFTER hunk D | `FIXTURE RC=0`, `|qwen4exp|Meta|MoE| OK (1.21e-07)|SKIP`, `Summary: all 4 test(s) passed` (`Temp/opencode/fixture-hv.log`). | high
| FULL `test-llama-archs` (all arches) on `build-vulkan-static` AFTER hunk D, instrumentation stripped | `FIXTURE RC=0`, `Summary: all 499 test(s) passed`, qwen4exp Meta row `OK (1.23e-07)` (`Temp/opencode/fixture-full3.log`). | high
| One earlier FULL run | `Summary: 499 test(s) executed, 4 failed`: the 4 fails are `refact|B70` single-GPU rows at NMSE 1.45e-04 / 1.34e-04 against the 1e-4 threshold, not Meta rows and not touched by any hunk. Same rows pass on the next run. | medium - read as flaky tolerance on the B70 rows, not as a hunk effect
| Real-model gate on `build-vulkan` (`llama-cli ... -sm tensor -fit on -ngl 99 -fa on --jinja -c 16384 -ctk q8_0 -ctv q8_0 -lv 4 -n 48 --temp 0 --seed 42`) | prefill 62 tok (5.19 t/s) + eval 16 tok (2.89 t/s), coherent generation to the model's own EOS, `graphs reused = 15`, no AV, no :537, no crash (`Temp/opencode/gate-hunkD6.log`, written by `run-gate-node.mjs`). 48-token count truncated by EOS against a one-sentence instruction. | high
| `test-thread-safety` under the shared suite | `Exit code 0xc0000409` once in `ctest-vk2.log` (`Validation Error: UNASSIGNED-Threading-MultipleThreads-Write` on `vkDestroyBuffer` + `device lost on Vulkan0`), PASSED standalone with the exact ctest args (`All threads finished without errors`) and again in `ctest-vk3.log`. Two llama-server keepers plus a stray llama-cli were alive at the failing time, and the test runs default `-sm layer`, so the meta backend is not in play. | high - read as GPU contention, not a hunk effect
| CPU-only gate (`-ngl 0`) | passes with 3.0 t/s, coherent. Proves the AV is Vulkan-execution-path-specific while the meta bug itself is backend-neutral. | high
| Ruled out | DSV4_HC fusion (`GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` + `GGML_VK_DISABLE_FUSION=1` still AV'd); the earlier Vulkan `ErrorOutOfDeviceMemory` was transient GPU/driver state from dead processes, self-recovered. | high

## Commit verdict (the user's condition: commit once `-sm tensor` passes all unit tests)

- The tensor fixture is the only test that actually exercises `-sm tensor` for
  qwen4exp, and it is green: 499/499 on the static tree, all qwen4exp rows OK
  including `Meta`.
- `ctest -L main` on the shared `build-vulkan` is 40/40 exit 0 with all four
  hunks in `ggml-base.dll`, and does not include the fixture.
- Real-model gate green on `build-vulkan` with all four hunks.

So the user's condition was met and the two files went in as `97e230c8f`
("llama : fix tensor split for qwen4exp", `Assisted-by: OpenCode`) on
explicit approval 11-17. Nothing was pushed. The user's in-progress TQ/SYCL
work stayed uncommitted alongside it.

## Open questions

- Hunk D exempts any host-backed view, which is broader than the leaf case
  upstream wrote. Is that the principled answer, or should the graph builder
  stop adding host-side views of results to the meta graph in the first place
  (a `src/llama-graph.cpp` or scheduler fix rather than a meta fix)?
- Why does the real qwen4exp model never reach that node with a host buffer
  while the tiny fixture does? Size-dependent allocation, or an op-support
  difference between the two graphs? Untouched by hunk D either way - the real
  model was green before it and stays green with it.
- `refact|B70` NMSE flakiness (4 rows at ~1.4e-04 against the 1e-4 threshold in
  one run, clean in the next): pre-existing single-GPU noise, unrelated to the
  meta work, not chased.
- Is the host-view problem the same thing as upstream #24840 territory
  (spec-decode sub-batch abort under >=2 streams)? Treated as separate until proven.

## Source state to keep in mind

The temporary site-tagging instrumentation in
`ggml_backend_meta_buffer_simple_tensor` is REVERTED (`strip-instr.mjs`), and
`handle_bin_bcast` is back to the generalized text (not upstream). The
committed diff is 21 insertions / 7 deletions across the four hunks and
nothing else; `git diff` is now clean on both files.

## Why tensor-split weight load is slow (SYCL, 2026-11-29, code review, corrected)

Field observation: Gyro L under `-sm tensor` loads weights slowly on SYCL
with GPU utilization alternating between the two cards, and runtime is poor
(pp 94.75 / tg 9.53). Vulkan tensor with `GGML_VK_AR_EXT_SEMA=0` behaves
like layer split. Full read of the load path (correcting an earlier, partly
wrong version of this section):

1. Weight allocation itself is NOT the duplication source.
   - `llama-model.cpp:2022` calls `ggml_backend_alloc_ctx_tensors_from_buft`,
     which for a meta buft dispatches to
     `ggml_backend_meta_alloc_ctx_tensors_from_buft`
     (ggml-backend-meta.cpp:1840): it calls `init_tensor_impl` per tensor to
     compute the per-device `ne` slices, then allocates per-device buffers
     with the sliced sizes. Split tensors get slices.
   - The MAX-of-full-size in `ggml_backend_meta_buffer_type_get_alloc_size`
     (:321) and the same-size-per-device loop in the generic
     `alloc_buffer` (:1815) only apply to buffers laid out through the
     generic path (dummy buffers, ggml-alloc/sched fallbacks), not to
     weight loading.
2. What IS duplicated by design: MIRRORED tensors.
   - `llama_meta_device_get_split_state` (src/llama-model.cpp:377) falls
     through to `GGML_BACKEND_SPLIT_AXIS_MIRRORED` (:604) for anything that
     does not match its regexes: `token_embd`, all norms, and every PLE
     tensor (`blk.N.ple_key`, `ple_value`, `ple_norm_key/query/conv`,
     `ple_conv1d` - src/llama-arch.cpp:551-556). Gyro L's 27.5 GB PLE is
     either mirrored onto both GPUs or pushed into the shared pinned
     `SYCL_Host` (that is the 31.7 GB request; meta host buft = the single
     shared host buft, :381-399, so it is one pinned region, not 2x).
   - `set_tensor` for MIRRORED (:1633) writes the full data to every device:
     full disk->pinned->GPU traffic twice.
3. Async pinned-staging uploads are disabled under tensor split, and the
   real blocker is events, not the buft gate.
   - `load_all_data` (src/llama-model-loader.cpp:1744-1816): the gate
     `buft != ggml_backend_dev_buffer_type(dev)` (:1764) PASSES for meta
     (the meta buft is the meta device's default buft). The next check
     (:1772) requires `caps.async && caps.host_buffer && caps.events`; the
     meta device hardcodes `events = false` (ggml-backend-meta.cpp:134) and
     `event_new = nullptr` (:201), so event creation would fail anyway and
     async is switched off. Fallback: full-size pageable `std::vector`
     per tensor (:1957) + one blocking `ggml_backend_tensor_set`.
   - Even with events, the loader's 1 MiB chunked jobs call
     `ggml_backend_tensor_set_async(upload_backend, cur, ptr, offset, size)`
     with offset != 0, and meta `set_tensor_async` (:1995) asserts
     `offset == 0` and `n_segments == 1`. The sync path (:1556-1607) already
     handles multi-segment offsets; the async path does not.
   - Layer split keeps plain per-device bufts, so async staging is active
     there. That is the whole layer-vs-tensor load-speed gap.
4. Sync meta `set_tensor` (:1544) copies to each device sequentially with
   blocking calls. That is the alternating single-GPU load pattern.
5. SYCL has no `set_tensor_2d` (`NULL` at ggml-sycl.cpp:934/1436) and no
   `set_tensor_2d_async` (:6335), so axis splits degrade to per-row
   `set_tensor` loops; Vulkan has real 2d paths (:13544, cpy_tensor_async
   :14040). Minor next to (3), but it caps what async would gain.

## Plan to fix 1+2+3 for real (no shortcuts)

Phase 0 - ledger, no GPU, ~30 min:
- Dump Gyro L + PLE GGUF tensor names/sizes (`gguf_dump`), classify against
  the split regexes, and sum MIRRORED bytes per device. Re-parse the
  existing SYCL-MEMTRACE lines from the user log to see which buffer sizes
  failed on which device. This settles where the VRAM/pinned pressure
  actually is before any code change.

Phase 1 - parallel fan-out (fix 1), ~half a day, low risk:
- `ggml_backend_meta_buffer_set_tensor` / `get_tensor` / `memset_tensor`
  (:1544/:1672/:1442): run the per-device copies on one thread per simple
  buffer instead of sequentially; collect `std::exception_ptr`, sync all
  backends at the end (sync semantics unchanged).
- MIRRORED case: write device 0 from host, then
  `ggml_backend_tensor_copy_async(backend0 -> backend_j, simple_t0, simple_tj)`
  for the rest. Both backends already have dev2dev paths (SYCL L0/peer
  memcpy ggml-sycl.cpp:770-793; Vulkan cpy_tensor_async :14040). Halves
  host->device traffic on mirrored tensors.
- Verify: gemma-4-E4B `-sm tensor` load time + the real-model meta gate.

Phase 2 - async uploads under meta (fix 3), ~1 day:
- Implement meta-device events: a meta event holds one simple event per
  sub-device; `event_record` records all, `event_synchronize` waits all,
  wire into the meta device iface (:188-206, currently nullptr).
- Relax meta `set_tensor_async`/`get_tensor_async` (:1995/:2040): drop the
  `offset == 0` / single-segment asserts and port the segment loops from
  the sync versions (:1556-1607) using `set_tensor_2d_async`; PARTIAL axis
  keeps a sync fallback (tmp division is host-side anyway).
- Loader needs no gate change: meta host buft is the shared pinned buft,
  events now exist, jobs flow through the meta backend.
- Verify: same gemma load time (expect a big drop), then Gyro tensor load.

Phase 3 - stop mirroring the big tensors (fix 2), days, correctness risk:
- Add PLE patterns to `llama_meta_device_get_split_state`: `ple_key` /
  `ple_value` split axis 1 with the same segment machinery as q/kv,
  `ple_conv1d` like `ssm_conv1d`, norms axis 0, with the PLE output tensor
  as the reference for allreduce placement.
- Extend the meta op-propagation engine (ggml-backend-meta.cpp:498-1191)
  for every op in the PLE subgraph so intermediate split states resolve;
  `init_tensor_impl` GGML_ABORTs on UNKNOWN (:1307), so any unhandled op
  in the chain fails fast at load, not at runtime.
- `token_embd`: mirror stays (needed for gather on both devices) unless a
  vocab-axis split with allreduce shows up as worth it later.
- Verify: NMSE/quality pass on Gyro (existing tooling), pp/tg A/B, VRAM
  ledger from phase 0 re-run.

Also worth doing while in there (small, optional):
- SYCL `set_tensor_2d` / `set_tensor_2d_async` (mirror the Vulkan row
  handling); without it phase 2 gains are capped for axis-split weights.
- Slice-aware `ggml_backend_meta_buffer_type_get_alloc_size` (:321); only
  affects ggml-alloc/generic paths, so small effect.

Order rationale: phases 1+2 remove the alternating serialization and the
pageable-sync staging, which is most of the load-time pain, at low risk.
Phase 3 is the only part that touches the split-state engine and the PLE
compute graph, so it goes last and behind its own quality gate.

## Phase 0-2 executed (2026-11-29/30)

Phase 0 (ledger, gguf-py row/byte table for Gyro L):
- main file 50.21 GiB: 48.64 GiB split across devices, only 1.57 GiB/device
  mirrored. The earlier "PLE gets mirrored" worry was wrong for the main file;
  the 26.82 GiB PLE is one tensor (`per_layer_token_embd.weight`) in the
  separate PLE gguf and stays on disk via the n-gram on-disk path.
- byte volume is dominated by `ffn_{gate,up,down}_exps` (327,680,000 B each
  per layer) and `blk.N.attn_qkv.weight` (27,852,800 B, segmented q|k|v).
  Average split row is 15,769 B.

Phase 1 (parallel fan-out): meta `set_tensor`/`get_tensor`/`memset` now run
the per-device copies concurrently; segmented tensors are written per-slice
instead of full-size per device. Verified end to end: Gyro L `-sm tensor` +
`--ple` loaded 49/49 in 836 s (was: aborting or worse).

Phase 2 (async uploads under meta): meta events fan out to one event per
simple device (`ggml_backend_meta_event_context`), caps report
`events = true`, and `set/get_tensor_async` were rewritten to mirror the
sync segmented paths via `ggml_backend_meta_row_pieces` +
`ggml_backend_meta_segmented_foreach` (1D edge pieces + one batched 2D call
for interior rows). The loader gate passed unchanged. Verified: Gyro L load
354.4 s, 49/49 offloaded, generation OK; gemma-4-E4B warm 14.4 s / cold
38.2 s. Loader breakdown: `event-sync 2.429 s, file-read 46.662 s,
upload+record 273.292 s`.

## The remaining 273 s: per-row enqueue cost (root-caused and fixed)

Ruled out first, with a standalone probe on the B70 (`Temp/opencode/probe2d`):
- enqueue cost of a normal async memcpy: 2.3 us, and it does not grow with
  queue depth;
- `ext_oneapi_submit_barrier` enqueue: ~0;
- first-touch page mapping on fresh device memory: copies at 8.1 GiB/s even
  on never-touched pages;
- PCIe: 7.5-11.4 GiB/s on contiguous copies.

Instrumenting the real load (temporary, since removed) attributed everything
inside `ggml_backend_meta_set_tensor_async`: `copy=89.1 s` out of ~91 s wall
per 16 GiB; `get_split_state` 0.035 s, `event_record` 0.157 s. 39.3 M row
copies were issued for 16 GiB - ~367 B per enqueue. Every 2D piece reaching
a device is *strided* (each device owns a slice of every row), so with
SYCL's iface NULL at `set_tensor_2d_async`, `ggml_backend_tensor_set_2d_async`
degrades to one `q.memcpy` per row.

Probe geometry sweep, GiB/s (per-row loop vs one `zeCommandListAppendMemoryCopyRegion`
on the queue's own immediate command list):

| geometry                     | per-row loop | L0 region | strided kernel |
|------------------------------|--------------|-----------|----------------|
| 515 B rows x2033 (q8_0)      | 0.09         | 10.3      | n/a            |
| 515 B rows, strided src      | 0.22         | 10.4      | n/a            |
| 437 B odd, unaligned origins | 0.16         | 10.1      | n/a            |
| 148481 B odd rows x70        | 9.7          | 10.9      | n/a            |
| 74240 B rows x452            | 8.0          | 13.2      | 5.2            |
| 64 B rows x16384             | 0.02         | 3.1       | 6.3            |

Small odd rows are exactly what the Gyro load issues, and there the per-row
loop runs 50-100x under the bus. The L0 region copy handles every geometry -
odd widths, odd pitches, unaligned origins - correctly and at full speed.

Fix (this session): `set/get_tensor_2d_async` implemented in ggml-sycl.cpp
via a shared `ggml_sycl_copy_2d` helper: region copy on the queue's native
immediate command list (`sycl::get_native<ext_oneapi_level_zero>`), guarded
by `GGML_SYCL_SUPPORT_LEVEL_ZERO_API` + `g_ggml_sycl_use_level_zero_api` +
32-bit field ranges, falling back to the per-row SYCL memcpy loop (same
result, just slow) otherwise. Ordering is preserved because the append lands
on the same queue the event barrier is submitted to.

Verified after the fix (same Gyro L `-sm tensor --ple` load):
- whole cli run 204.6 s (p7 run of the same shape before: 150 s cut at
  ~24 GiB); meta copy total for the full 49.57 GiB: **7.48 s** (was ~273 s);
- 126.4 M rows in 71k batched 2D calls, zero L0 fallbacks logged;
- cold gemma-4-E4B: `upload+record 0.436 s` - the load is now pure disk.

Remaining load time is disk-bound: the loader sustains ~0.25 GiB/s from the
E: volume while the GPU copy path does 10+ GiB/s, so the progress bar still
stalls wherever the disk stalls; that is I/O, not the upload path.

## Phase 3 reframed

PLE is a lookup table read by n-gram index, not a dense weight: reading the
needed rows from disk (`--ngram-on-disk`, 64 threads, row cache) is the right
design and is already in place. Splitting `per_layer_token_embd.weight` across
GPUs would not reduce load time and adds split-state engine risk for nothing,
so Phase 3 as originally written is dropped.


# Design: fast TQP MUL_MAT for SYCL (ESIMD project)

Goal: close the prompt-processing (and later decode) gap of the trellis TQP5/6/7
weights on the SYCL backend (2x Arc Pro B70) toward the Vulkan numbers.

## Measured baseline (2026-12-02, Gyro L TQ3_0-noPLE + --ple, ~13k-token prompt, -sm tensor -fa on)

| config | SYCL pp | Vulkan pp | ratio |
|---|---|---|---|
| -b 2048 -ub 512 (default) | 169.8 t/s | 386.6 t/s | 2.28x |
| -b 2048 -ub 2048 | 255.5 t/s | 694.8 t/s | 2.72x |

## Why SYCL is slow

1. `ggml_sycl_supports_mmq` returns false for every type (`ggml-sycl.cpp:4039`,
   "accuracy issues in MMQ"), so there is no batched quantized GEMM at all.
2. The model weights are TQP5/6/7 (~48.4 GiB) + Q8_0 (5.2 GiB). For `ne11 > 8`
   every TQP MUL_MAT falls through to `ggml_sycl_op_mul_mat_sycl`: chunked
   dequantize to F16 scratch + oneDNN gemm, repeated per ubatch. That is why
   `-ub 2048` gives SYCL +50% (dequant amortized 4x) while Vulkan barely cares.
3. Vulkan handles TQP in the coopmat mmk path (`ggml-vulkan.cpp:2325`): decode
   happens inside the shader, no scratch, ~250 TFLOP/s effective at ub 2048.
4. SYCL reorder/ESIMD covers Q1_0/Q4_0/Q8_0/Q2_K..Q6_K only
   (`ggml-sycl.cpp:4045-4110`). TQP has no reorder layout, no ESIMD, and
   `dpas` is used nowhere in ggml-sycl (the existing ESIMD matvec is plain
   `simd<float>` ops, `dmmv.cpp:1900-1946`, `esimd.hpp`).

## TQP format (from the code review, authoritative)

- `block_tqp5/6/7 = { half d; uint8_t qs[8*k]; }`, 42/50/58 B per 128 weights,
  k = 5/6/7 bits per step, 2.625/3.125/3.625 bpw (`ggml-common.h:239-259`).
- Inference decode needs no Viterbi (it is offline). Step t (weights 2t, 2t+1):
  read the 16-bit window at stream bit `(63 - t)*k` of the 64k-bit circular
  (tail-biting) stream (`tqp_state`, `ggml-common.h:2289-2297`), hash it
  (`tq2t_hyb_index`: one u32 multiply, `ggml-common.h:2268-2271`), read the fp16
  codebook pair `tq2t_lut_f16[2*idx]` (`ggml-common.h:1994`), scale by d.
- Bit-exact references: CPU decode (`ggml-quants.c`), `tests/test-tqp.cpp`
  (ref vectors from agention-infer; checks GET_ROWS/MUL_MAT/MUL_MAT_ID on all
  backends), `tests/test-backend-ops.cpp:11594-11600` (TQP perf shapes,
  batches 32/128/512).

## Key design decision: in-kernel decode, no reorder

A reorder that pre-expands the per-step states costs ~16 bits per k-bit step,
i.e. ~8.1 bpw vs native 2.6-3.6 bpw - about 3x the weight bytes (~110 GiB on
this model), which does not fit 2x33 GiB. Vulkan avoids reorder by decoding
inside the shader (`tqp.glsl`); we do the same. The native layout is already
lane-friendly: the k-step windows of 4 consecutive steps fit one 64-bit word
(S = (60-4l)*k is u16-aligned, span 3k+16 <= 37 bits), and CUDA/AVX2 exploit
this (`tq.cuh:112-134`, `arch/x86/quants.c:4311`). Reorder stays out of scope;
if a later measurement says a small per-block side table wins, it can be added
on top.

## Stages

- A (done first, small): cheap-decode fixes in `tqp.hpp`
  - `tqp_states4<k>`: 4 step states of one lane from one wrapped u64 window.
  - `tqp_pair`: one hash + one codebook read serves both weights of a pair
    (today `tqp_weight_at` recomputes the full state+hash+2 LUT loads per
    weight, and the dmmv dequantizer decodes the same pair twice for v.x/v.y).
  - rewrite `vec_dot_tqp_q8_1` (mmvq, ne11 2..8 incl. MTP verify) with these;
    bit-exact same summation order.
  - `tqp_lane_weights`: 8 lane weights in stream order, the tile primitive the
    stage B kernel will consume.
- B (portable batched kernel): new SYCL tiled gemm for TQP with in-kernel
  decode, `ne11 > 8`, no scratch, no oneDNN - the SYCL analog of Vulkan mmk.
  Dispatch in `ggml_sycl_mul_mat`; validate with the existing test-backend-ops
  TQP shapes; measure vs dequant+oneDNN at ub 512/2048.
- C (fast layer): ESIMD variant of the B kernel (row-pair x col-tile,
  `simd<f16>` MAC following the `esimd.hpp` trait pattern). Highest ceiling
  (trellis-serve EXL3 ESIMD on B70: 3.6-6.5x llama.cpp) but a new subsystem;
  only after B is measured.

## Validation discipline

- `test-tqp.exe` (bit-exact decode + ops on all backends) after every stage.
- `test-backend-ops -o mul_mat` trellis cases for correctness at batch shapes.
- pp bench (run-cli-sycl.ps1, 13k-token prompt file) for stage B/C deltas;
  tg bench for stage A (mmvq window).
- Keep the fallback: stage B/C dispatch behind a support predicate + env knob so
  dequant+oneDNN stays available for comparison.

## Stage A results (2026-12-03)

`tqp.hpp`: `tqp_pair`/`tqp_weights2` (one hash + one codebook read per pair),
`tqp_states4<k>` (4 step states from one wrapped u64 window), rewritten
`vec_dot_tqp_q8_1`, deduped `dequantize_row_tqp_sycl/_f32`. `tqp_weight_at`
removed (all callers moved to the pair form).

- test-tqp / test-tqk / test-tq2t: ALL OK (bit-exact get_rows, mul_mat batch
  1..9 on SYCL0/SYCL1/CPU).
- Controlled tg A/B (Gyro L + PLE + mtp draft, --spec-type draft-mtp
  --spec-draft-n-max 3, -sm layer, temp 0, 700 tok): 18.9 -> 20.9 t/s (+10.6%).
  pp unchanged (17.7/17.8), as expected - pp is the dequant+oneDNN path.
- Note: `-sm tensor` tg is much slower here (12.3 t/s) than `-sm layer`; the
  stage A MTP verify gain shows up in the layer-split config.

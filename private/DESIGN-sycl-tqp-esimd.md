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

- A (done, 6cb210b2d): cheap-decode fixes in `tqp.hpp`
  - `tqp_states4<k>`: 4 step states of one lane from one wrapped u64 window.
  - `tqp_pair`: one hash + one codebook read serves both weights of a pair
    (today `tqp_weight_at` recomputes the full state+hash+2 LUT loads per
    weight, and the dmmv dequantizer decodes the same pair twice for v.x/v.y).
  - rewrite `vec_dot_tqp_q8_1` (mmvq, ne11 2..8 incl. MTP verify) with these;
    bit-exact same summation order.
  - `tqp_lane_weights`: 8 lane weights in stream order, the tile primitive the
    stage B kernel will consume.
- B (portable batched kernel): batched fused TQP gemm with in-kernel decode,
  incl. native MUL_MAT_ID routing. This is the pp fix - see the model below.
- C (fast layer): ESIMD dpas variant of the B kernel inside the same skeleton
  (`esimd.hpp` trait pattern, `GGML_SYCL_DMMV_HAS_ESIMD` gate). Only after B.

## Model structure (measured from the Gyro L GGUF, 2026-12-03)

`qwen4exp`: 48 layers, hidden 2560, GQA 24Q/2KV (head_dim 128), hyperconn,
DSA indexer, PLE 16 heads. MoE: 512 experts, 10 active, expert FFN 640.
ALL TQP tensors are 3D expert stacks: `[2560x640x512]` (gate/up),
`[640x2560x512]` (down) - 144 tensors, 45.1 GiB, 112.4G elements.
Q8_0 4.8 GiB (attn proj, shared experts, embed, lm_head), TQK6/7 indexer only.
Consequence: the pp TQP traffic is all **MUL_MAT_ID**, and
`ggml_sycl_mul_mat_id` loops per token-expert row: 2048 tokens x 10 experts x
3 mats x 48 layers = 2.95M ne11=1 GEMV launches per 2048-token ubatch.
At ~2.7 us/launch that is ~8.0 s - matches the measured 8.02 s (255 t/s).
Vulkan (695 t/s = 2.95 s) has the same problem, better masked.

## B70 hardware (Intel datasheet)

32 Xe2 cores, 256 EU + 256 XMX, boost 2.8 GHz:
FP32 SIMD 22.94 TF | FP16x2 SIMD 45.9 TF | XMX dpas f16/bf16 183.5 TF
(f16 == bf16 rate, int8 367 TOPS) | 32 GB GDDR6 @ 608 GB/s per card.
L2 size not published (assume 16-32 MiB).

## Roofline: TQP gemm per ubatch 2048, per GPU, 2-way TP

Work = 48 x 10 x 3 x 1.64M MAC x 2 x 2048 tok = 4.83 TFLOP;
native x traffic = 22.6 GiB. Ideal = max(26 ms, 37 ms) = 37 ms -> ~55k t/s.
Current 8020 ms = 217x below the ceiling: the gemm rate is NOT the binding
constraint today, launch overhead is.

| # | design | compute | traffic | binding | t/s (est) |
|---|---|---|---|---|---|
| D0 | today: per-id GEMV + dequant f16 scratch + oneDNN | 4.83T | 22.6 + 322 GiB | launch + scratch BW | 255 (meas) |
| D1 | batched fused SIMT, y f16, f32 acc @60% | 351 ms | 23 GiB | compute | ~5.6k |
| D2 | batched fused SIMT, f16x2 MAC @60% | 176 ms | 23 GiB | compute | ~11.2k |
| D3 | ESIMD dpas f16 @35-50% | 75-105 ms | 23 GiB | BW | ~25k |
| D4 | ESIMD dpas bf16 | = D3 (same rate) | 23 GiB | BW | ~25k |
| D5 | ESIMD dpas int8 (y q8_1, decoded->s8) | 44-80 ms | 23 GiB | BW | ~28k |
| D7 | per-ubatch bf16 scratch + oneDNN bf16 | 33 ms | 237 GiB | scratch BW | ~5.0k |
| D6 | persistent f16/bf16 weight copy | - | 210 GiB > 66 GB | dead | - |

## Stage B decisions (2026-12-03, with the user)

- One ultra-fast path, no legacy-compat branches; fast path stays default-on.
- B1: batched fused TQP gemm (D1: y f16, f32 accumulate, no half acc) in a new
  `ggml/src/ggml-sycl/tqp.cpp`, tile 2 rows x 16 cols per workgroup (2 subgroups
  of 16 lanes), y staged in local memory per 128-k-block, row-grouped launch for
  L2. MUL_MAT_ID: counting sort of ids -> per-expert batched launches through
  the same kernel, replacing the per-id loop at n_tokens > 8.
- f16 for the fused dpas (B2), NOT bf16: same XMX rate on B70, better mantissa
  for the fp16 codebook products (bit-exact-ish vs the CPU reference).
- bf16 provisioning targets the scratch/oneDNN path (`GEMM_BF16BF16F32_64`):
  extend `ggml_get_to_bf16_sycl` (convert.cpp:864, now only F32/F16/BF16) with
  the quant types, and use bf16 scratch + bf16 row_gemm in
  `ggml_sycl_op_mul_mat_sycl`. Gate: micro-bench f16 vs bf16 scratch on the
  test-backend-ops TQP shapes first; oneDNN GPU f16 matmul may use a slow path.
- C1 (int8 dpas, D5) only if B2 measures below ~30% XMX utilization.
- Calibration before coding: test-backend-ops mul_mat/mul_mat_id TQP perf
  cases (batch 32/128/512) per backend -> per-op us -> predicted pp.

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

## Stage B v1 results (2026-12-03): FAILED, default OFF

`tqp.cpp` batched fused in-kernel-decode gemm (tile 2x16, x staged in SLM per
128-k block, f32 fma). Correct (test-backend-ops mul_mat + mul_mat_id TQP
cases OK), but perf A/B vs dequant+oneDNN (`GGML_SYCL_ENABLE_TQP_GEMM=1/0`,
test-backend-ops perf, SYCL0):

| case (tqp6, f32)                                | gemm ON    | oneDNN OFF |
|-------------------------------------------------|------------|------------|
| MUL_MAT_ID 32 mats  m=640  n=512  k=2560        | 318 GF     | 10.5 TF    |
| MUL_MAT_ID 32 mats  m=2560 n=512  k=640         | 409 GF     | 10.8 TF    |
| MUL_MAT 4096x512x14336                          | 285 GF     | 48.4 TF    |
| MUL_MAT_ID 512 mats m=640  n=128  k=2560        | 254 GF     | 274 GF     |

33-170x slower than oneDNN where oneDNN is effective; only par at 512 mats.
Default flipped to `GGML_SYCL_ENABLE_TQP_GEMM=0` (code + knob kept as
scaffolding for stage C).

Reinterpretation of the pp bottleneck: dequant+oneDNN is fast at scale
(10-48 TF, oneDNN uses XMX). The 512-expert path is slow because of
per-call overhead, not gemm throughput: ~70-108 us per per-expert mul_mat
(512 experts x 3 mats x 48 layers = 73.7k calls/ubatch, ~40 rows each).
Earlier "old path = 274-520 GF" calibration numbers were measured with the
kernel dispatching (default was 1), and the kernel happens to match the old
path at 512 mats - the old path was never the 300 GF figure at large shapes.

Implication for stage C: an ESIMD dpas kernel must beat ~10 TF to be worth
it, AND must collapse the per-expert launches (grouped gemm: one launch per
layer per matrix type over row-sorted ids), or the dispatch overhead floor
(~15-20 us/launch x 512) stays. Naive fma + trellis decode is ALU-bound at
~0.3-0.4 TF; dpas f16 is mandatory.

## Stage C design (2026-12-03, with the user): ESIMD dpas grouped gemm

Toolchain: DPC++ 2026.1 `sycl::ext::intel::esimd::xmx::dpas<8, 8, float, half,
half>` (fp16: systolic 8 x 2/dword -> K=16, exec size N=8/16, Xe2 uses 16;
M = RepeatCount <= 8). Both dpas operands are row-major [rows x K16] tiles and
the hardware computes `C[m][n] += dot(A_row_m, B_row_n)`: weights in llama's
[m x k] row-major layout are one operand, token rows the other - no transpose
anywhere.

Cost model: XMX f16 peak 183.5 TF (B70). Per pair (2 weights) the decode is
~1.5 vec ALU ops (state shift, one 0x9e3779b1 multiply, >>21 hash) + one 11-bit
gather from the 8 KB `tq2t_lut_f16` (L1-resident) + one f16 scale. Gathers at
~32 elem/cycle make the kernel ~1.5-2x over the XMX bound -> expect 30-60 TF.
Gate: >= 3x oneDNN on the 512-expert shapes, else stop and rethink.

C0 kernel (rewrite of tqp.cpp): ESIMD WG = 4 threads (dmmv pattern,
`[[intel::sycl_explicit_simd]]`), thread tile 16 weight rows x 16 tokens,
C = simd<float,256> f32 accumulate (D1), the 4 threads split the 128-k blocks,
C reduced through SLM. Per k-block: x tile staged f32->f16 in SLM (16 gathered
token rows); w tile decoded to SLM in 32 unrolled chunks c (row c/2, half c%2 =
steps 32h..32h+31 of one row), 32 lanes x 1 pair each; then 16 dpas. The
circular 64k-bit stream is decoded without wrap by loading 16 words (64 B,
words 12..15 = the first 3 stream bytes + d, harmless), storing a copy of words
0..2 behind the block (the 80 B block is writable in the tensor), then
`bit_cast_view<uint64_t>()` and per-step register shifts from a lane-local
virtual bit base (96 / 256): every window is contiguous in the view.
Dispatch/gate/knob unchanged from stage B (default off); SIMT kernel kept for
row_diff < 16 or ncols < 16 and for non-Intel builds.

C2 (the real pp win): grouped launch, one kernel per MUL_MAT_ID op: the host
builds a tile table from the already counting-sorted ids (expert per 16-token
tile, sorted token indices, tail padded), grid = row_tiles x tok_tiles, kernel
reads the tile descriptor. Removes the 512-expert per-call overhead
(~70 us x 512 x 3 x 48 = the pp floor today).

## Stage C results (2026-12-05): perf gate FAILED, fused dpas parked

The register-only fused kernel (tqp-dp2 mode 18 idiom, production form in
`tqp.cpp`) is correct (ops gates 222/222 MUL_MAT + 333/333 MUL_MAT_ID,
type_a=tqp) but measures 0.33-0.77 TF against oneDNN 3.7-11 TF on the
512-expert shapes. The decode ALU cost (hash + gather + scale per pair) does
not overlap the dpas well enough at this tile shape; it is 1-2 orders of
magnitude short of the >= 3x-oneDNN gate.

The knob `GGML_SYCL_ENABLE_TQP_GEMM` stays default OFF in the backend
(`ggml-sycl.cpp:108`, `:367`); the kernel and probes stay as scaffolding. The
pp fix is NOT a faster per-call gemm - see C2 plan below.

`-sm tensor` verification pass (knob=1): the `[tqp-gemm]` marker fires on both
devices (dev=0 rows=256 ldc=256, dev=1 rows=384 ldc=384, sum=640 rows/expert;
the meta-backend split + ldc logic is correct), no hang, clean exit, coherent
generation. pp: 237.2 t/s (knob=0) vs 79.1 t/s (knob=1). The earlier apparent
1800 s "hang" was only the GGML_SYCL_DEBUG=1 log flood (292 MB stderr), not a
deadlock.

## oneAPI 2026.2 retest of the backend defects (2026-12-06)

icx 2026.2.1 (Build 20261118) compiles every probe clean. Retest verdicts on
2x Arc Pro B70 (all probes in `private/tools/tqp-probes/`, plus throwaway
micro-probes for the new findings):

| defect | 2026.1 | 2026.2 verdict |
|---|---|---|
| D1: half/u16 `block_store` < 64 elems into SLM silently dropped (generic ptr) | broken | **FIXED via the accessor API**: `block_store(local_accessor, simd)` works at 16 halves / 32 halves / 16 f32 / 32 f32 / 64 f32 (`slmd.exe` modes 1,2,6,7,8); `block_load` accessor readback works (mode 9) |
| D2: ESIMD gather over SLM returns zeros | broken | **STILL BROKEN, worse**: generic-ptr gather, accessor gather (lacc-ga), and native `slm_gather` all die silently (RC=0, no output) on every staging variant (modes 3,5,10,11,12). `gsem4-probe` modes 4/5 (typed-ptr SLM u32 gather, both strides) confirm: return all zeros |
| D3: separate `local_accessor`s alias (same SLM base) in explicit-simd kernels | broken | **STILL BROKEN** (slm17 v0: `a2-a1=0`; single fused accessor still required) |
| global-memory gather offset semantics | byte offsets | **BYTES, unchanged (RESOLVED 2026-12-07)**: `gsem4-probe` (correct symmetric WG, no early-return) shows global u32/u16 gathers read BYTES under 2026.2 - mode 1 (u32 stride 4) and mode 2 (u16 stride 1) both BYTES-match exactly. The earlier "2026.2 = ELEMENTS / flips" reading was a broken-probe artifact: the throwaway `gmat`/`gsem` used a 1-lane `nd_range<1>` with `if (local_id!=0) return;`, the same structure that now fastfails the host (-1073740791), and hand-computed references that ignored unaligned reads. Stride-1 u32 returns the (correct) unaligned dword at the byte offset, e.g. `4009754624`, which the wrong reference misread as "elements". The N-deduced `gather(ptr,offs)` form and u16 stride-4 return zeros (broken codegen - production never uses them, it uses explicit `gather<uint32_t,N>`/`gather<uint16_t,N>`). u8/u16 explicit gathers still work |
| slm18 skeleton variants | partial | all 12 variants report bad=0 on 2026.2 |

Consequences:
- The fused dpas kernel's byte-offset LUT/bitstream gathers (`tqp.cpp:181`,
  `:196`) are CORRECT as-is under 2026.2: `tqp-dp2-probe` (an exact copy of the
  production kernel, rebuilt with icx 2026.2) reports `bad=0` for mode 18 at
  k=5/6/7, and the 2026-12-06 ops gates passed on the genuine 2026.2 build. NO
  element-offset change is required or wanted - applying one would break the
  currently-correct kernel. The parked fused path stays default-off only for
  the perf-gate reason, not correctness.
- SLM staging is usable for STORE/load only (accessor API); any gather-shaped
  SLM access stays out of the design.
- oneDNN is unchanged by the migration: the 2026.2 kit ships a 0-byte
  `dnnl.dll` stub, `dnnl/latest` still resolves to the 2026.1 component, both
  report oneDNN 3.13.2 @ c852e73. Only the compiler moves to 2026.2.
- `builds-sycl.ps1 -Reconf` now purges the cached toolchain keys
  (`cmake -U CMAKE_CXX_COMPILER* ... -B build-sycl`) so a new setvars PATH
  switches the toolchain without deleting the whole cache. THE TRAP:
  `IntelSYCLConfig.cmake` REALPATHs `SYCL_COMPILER` once and caches
  `SYCL_PACKAGE_DIR` (and `SYCL_INCLUDE_DIR`/`SYCL_LIBRARY*`); a compiler-only
  purge yields a HYBRID build - new icx frontend, OLD runtime headers/libs
  (observed: icx 2026.2.1 compiling against `compiler/2026.1/include` +
  `sycl9.lib`, and the ops gates pass there because 2026.1 semantics still
  apply). The purge list must include `SYCL_PACKAGE_DIR`, `SYCL_INCLUDE_DIR`,
  `SYCL_INCLUDE_SYCL_DIR`, `SYCL_LIBRARY`, `SYCL_LIBRARY_DIR`,
  `SYCL_COMPILER`, `SYCL_COMPILER_VERSION`, `IntelSYCL_DIR`. After the fix the
  configure banner must show `SYCL_INCLUDE_DIR: .../compiler/2026.2/include`.
- Gather semantics under the REAL 2026.2 headers: BYTES, same as 2026.1 (see
  the table row above + `gsem4-probe`). Production `tqp.cpp` gathers (`:181`
  byte offsets into the aligned bitstream base, `:196` `e*4u` into the f16 LUT)
  need NO change. The 2026-12-06 "element offsets" note was the gmat artifact
  and is retracted.

## C2 plan (2026-12-06, with the user): expert-grouped oneDNN - the pp fix

Validated against the trellis-serve recipe
(`C:\Users\admin\source\ai\trellis-serve\xpu\README.md`): they do NOT hand-write
big-M GEMMs; ESIMD/DPAS only for M<=128, everything large goes through
reconstruct-to-fp16/int8 + oneDNN, and their wins come from (a) int8 prefill
linears (per-row activation scale + static weight scale, 1.89x) and (b) oneDNN
Graph fused SDPA attention (80-90 TF). Same-card reference: tuned llama.cpp
SYCL Q4_K_M qwen3.8 prefill 4K = 999 t/s, 32K = 629 t/s (vs our Gyro L TQP
237 t/s pp - the expert path is the gap, not the dense path).

Design (replaces the 512 per-expert oneDNN calls in `ggml_sycl_mul_mat_id`,
`ggml-sycl.cpp:5235`):
1. One fused dequant kernel per layer/ubatch: all 512 experts of one matrix
   type decoded f32->f16 into a scratch with UNIFORM expert strides
   ([2560x640x512] -> contiguous slabs). Reuses the stage-B decode loop, pure
   stores (no SLM, no gather -> D1/D2-safe).
2. Tokens counting-sorted per expert (already done at `:5306-5399`), padded to
   bucket sizes; one strided-batched (or bucketed plain) oneDNN gemm per bucket
   instead of 512 calls: 512 -> ~32 dispatches per matrix.
3. Scatter + weighted-sum epilogue kernel back to the dst rows.
4. ids are currently D2H-copied per layer (`:5397`); keep them on device for
   the sort/scatter if the host table can be built GPU-side.
Later levers, in order: int8 prefill gemm (trellis recipe, needs a calibration
gate), oneDNN Graph fused SDPA attention.

Calibration targets before/after: llama-bench pp on Gyro L, and the 27B Q_K
models (Q4_K_XL/Q5_K_S/Q6_K under E:\DataVolume\Models) against the trellis
999/629 line.

### C2 implementation (2026-12-07)

Landed in `ggml-sycl.cpp` as `ggml_sycl_mul_mat_id_batched<weight_t>` (above
`ggml_sycl_mul_mat_id`), default-ON via the new runtime knob
`GGML_SYCL_MMID_BATCHED` (default 1). Dispatch: `ne12 > 1` only, after the ids
D2H; falls back to the per-expert loop when the gate rejects.

Gates (all must hold, else fallback): knob on, `g_ggml_sycl_enable_dnn`,
src0 type TQP5/6/7, f32 src1/dst, `ne00 % QK_TQP == 0`, contiguous src0,
routed rows < INT32_MAX. Deliberately TQP-only for now: other quant types may
carry the mmvq reorder `extra` which would poison `ggml_get_to_fp16_sycl`.

Mechanics:
1. Weight dequant: ONE launch of the existing `to_fp16_sycl` (TQP cases in
   `convert.cpp:741-746`) over the whole `[K,M,E]` tensor into
   `ggml_sycl_pool_alloc<weight_t>` scratch - uniform expert stride `K*M`.
   The template param is the future int8 (s8) drop-in point; int8 also needs
   per-block scales + a dnnl s8 gemm variant (later lever, NOT implemented).
2. Buckets: active experts grouped by next_pow2(count), min 8. Within a bucket
   the gemm batches are RUNS OF CONSECUTIVE expert ids (dnnl needs uniform
   batch stride). Typical routing lands nearly all experts in one bucket, so
   one matrix = 1-3 gemm calls instead of 512.
3. Padded slots: each expert gets `n_bucket` consecutive rows; pad rows gather
   from routed row 0 (`k_copy_src1_to_padded`, f32->f16 in-kernel). `dst_pad`
   is f32 `[total_padded][M]`; `k_copy_dst_from_padded` scatters only valid
   rows back. No weighted-sum here: MUL_MAT_ID in this graph applies router
   weights downstream, same as the old contiguous path.
4. gemm call: `DnnlGemmWrapper::gemm(ctx, M, n_bucket, K, w + e0*M*K, f16,
   1, K, M*K, src1_pad + base*K, f16, 1, K, n_bucket*K, dst_pad + base*M, f32,
   stream, run_len, run_len)` - the same a/b/c stride convention as
   `ggml_sycl_mul_mat_batched_sycl:3916`.

Notes:
- `mmid_counting_sort_rows` moved above `ggml_sycl_mul_mat_id` (shared by both
  paths); `#include <map>` added.
- f16 scratch per matrix: merged gate_up 3.36 GB, down 1.68 GB (full 512
  experts); with `-sm tensor` the expert dim splits per device so ~half each.
  Pool reuses across layers.
- Dequant traffic per matrix/ubatch is identical to the old path (it dequantized
  the same total bytes across 512 calls); the win is dispatch count and oneDNN
  batch efficiency.
- Validation: `builds-sycl.ps1` gates (`test-backend-ops -o MUL_MAT_ID
  -p type_a=tqp`) exercise the new path directly, knob default ON.

### C2 crash fix + perf verdict (2026-12-21)

Crash root cause (0xC0000005 in the batched path, seen from graph compute):
the bucketing used the `map::find` iterator AFTER `emplace()` on a miss, so
`it->second` was garbage and every expert that opened a NEW bucket was routed
into bucket 0. Wrong rows per gemm batch; faults only when routing produced 2+
buckets, which is why single-gemm shapes passed. Fix: `it =
bucket_of.emplace(...).first` (commit c2e22cb80). Gates green: MUL_MAT_ID
333/333 x4 runs, MUL_MAT 222/222 x2, mainline `n_mats=32,n_used=10` regression
family 236/236 x2.

Perf A/B (llama-bench, Gyro L TQ3_0-noPLE + --ple, -r 1 -p 2048 -n 128,
router unloaded and STAYING free - reload_events=0):

| config                     | knob=1 | knob=0 |
|---|---|---|
| -sm layer  -ub 512         | 26.98  | 28.45  |
| -sm tensor -ub 2048        | 14.18  | 14.45  |

No hop: the batched path is within noise of the per-expert loop (slightly
under). Dense control run (Qwen3.8-27B-Q4_K_XL, -sm layer): pp512 813 t/s -
the machine and oneDNN are healthy, so the MoE expert path is the gap, as the
roofline says. NOTE: the 237/255 t/s pp figures in this doc are NOT reproducible
on the knob=0 build today (measured 14-28 t/s on the same shapes); treat them as
history, the honest MoE pp baseline is ~14 t/s (tensor, ub 2048).

Tooling (2026-12-21): `builds-sycl.ps1 -Bench` gained `-Sm`/`-Ub`/`-Knob` and
runs llama-bench with `-v` (load/offload detail lands in stderr); it now also
guards the router free-window (the macube router autoloads within seconds of an
unload, so unload + poll-until-empty before any timed run).
`run-cli-sycl.ps1` accepts `-CliArgs` as a single comma string, fixing the
`pwsh -File` array join that passed all args as one token.

## What is NOT implemented (odit 2026-12-21, against this doc)

Status update (2026-12-21, second odit): items 1 and 2 below are DONE and
ops-gate green (see the knob table rows `GGML_SYCL_DNN_S8` /
`GGML_SYCL_DNN_BF16_SCRATCH`, both default-on). Item 5 reduced to verification:
fattn-onednn.cpp fully implements oneDNN Graph SDPA and the knob is default-on;
what is missing is proof that Gyro L shapes engage it (runtime print added).
Status update (2026-12-22, third odit): item 4 (C1 int8 dpas fused kernel) is
now CODED, gate green (222/222 + 333/333 at knob=2), and MEASURED SLOW - parked.
`tqp_gemm_dp_s8_kernel` decodes the trellis stream to s8 in-register and runs
dpas<8,8,s32,s8>; `mul_mat_tqp_gemm_s8_batched` batches consecutive experts for
the mmid padded layout (grid.z, uniform strides), wired into
`ggml_sycl_mul_mat_id_batched` behind `GGML_SYCL_ENABLE_TQP_GEMM=2`. Gyro L pp
matrix (PLE on SSD): knob=0 365/357/365 t/s vs knob=2 95/95/54 t/s at
pp2048/8192/512. The per-128-block decode (2 byte-gathers + 2 LUT gathers +
rounding per half-block, x16 rows) is compute-bound and costs more than the
f16 dequant traffic it saves. The lever needs the decode amortized - e.g. a
device-side s8 weight cache - not a faster kernel loop.

- int8 linears (the trellis "advanced" lever): dense path DONE via D8
  (`trellis_row_to_s8_sycl` + `row_gemm_s8`, default-on); mmid fused s8 kernel
  exists (knob=2) but is parked per the measurement above.
- bf16 scratch for the dequant+oneDNN path (D7): `ggml_get_to_bf16_sycl`
  (convert.cpp:864) still handles only F32/F16/BF16; quant types unconverted.
- ids stay host-side: per-layer D2H copy + host counting sort; the device-side
  sort/scatter variant was never built.
- C1 int8 dpas fused kernel: DONE + parked (see the 2026-12-22 status above).
- T5 fused SDPA (2026-12-22, DONE): oneDNN Graph SDPA and own TILE are within
  noise on Gyro L pp at 512/2048/8192, and oneDNN pays ~130 s graph compile per
  shape set; upstream MKL GEMM FA gives WRONG results on Battlemage (hsk=256
  masked GQA/MQA, kv >= 1024, ops gate ERR ~1.0). Both default OFF; own TILE is
  the default FA path, both levers stay env opt-in.

## Permanent tooling (2026-12-06)

- `private/tools/builds-sycl.ps1`: build (-j 8, icx OOMs at -j 24) + ops gates
  (`test-backend-ops -b SYCL0 -o MUL_MAT|-o MUL_MAT_ID -p type_a=tqp`) +
  optional `-Bench` llama-bench smoke. The script sets NO runtime knobs; to
  exercise the fused TQP path set `GGML_SYCL_ENABLE_TQP_GEMM=1` in the shell
  before invoking it (child processes inherit it).
- `private/tools/tqp-probes/`: canonical ESIMD ground-truth probes + README
  defect->probe map + build-probes.cmd / run-probe.cmd. Re-run these after any
  oneAPI upgrade before trusting a kernel design. `gsem4-probe` is the gather
  offset-semantics authority (BYTES for global, SLM gather broken); it MUST use
  the symmetric `nd_range<3>` WG form - a 1-lane `nd_range<1>` with early return
  fastfails the host on this driver and produced the retracted "elements" reading.

## Experimental options table (build key + runtime enabler)

There is no CMake option for the fused kernel: `tqp.cpp` is always compiled
into `ggml-sycl.dll` (`file(GLOB)`), the dpas body sits behind
`TQP_HAS_ESIMD` (`tqp.cpp:24-27`, `:106`). The knob is RUNTIME ONLY: the env
var is read once at SYCL backend init (`ggml_check_sycl`,
`ggml-sycl.cpp:367`), so it must be set in the shell BEFORE launching
llama-cli/server/bench/test-backend-ops. `builds-sycl.ps1` sets NO runtime
knobs (the `-TqpGemm` export was removed 2026-12-07 at the user's request);
invoke it with the var already set to gate the fused path.

| runtime enabler | build/compile gate | ps1 flag | backend default | what it enables | quality result | performance result | status |
|---|---|---|---|---|---|---|---|
| `GGML_SYCL_ENABLE_TQP_GEMM=1` | `tqp.cpp` compiled unconditionally; dpas body under `TQP_HAS_ESIMD` | none (removed 2026-12-07) | 0 | fused TQP5/6/7 gemm with in-kernel trellis decode, dpas f16 register-only (mode-18 idiom), MUL_MAT + MUL_MAT_ID when `ne11 > MMVQ_MAX_BATCH_SIZE(8)`, `ne0 % QK_TQP == 0`, f32 src1/dst, non-sycl-split buft | ops gates MUL_MAT 222/222 + MUL_MAT_ID 333/333 (`-p type_a=tqp`) green on 2026.1 and on the real 2026.2 build (2026-12-06); `-sm tensor` marker fires on both devices, coherent generation | FAILED the >= 3x-oneDNN gate: kernel 0.33-0.77 TF vs oneDNN 3.7-11 TF on the 512-expert proxy shapes; e2e `-sm tensor` pp 79.1 t/s (knob=1) vs 237.2 t/s (knob=0) | PARKED, backend default OFF; kept compiled as C2 scaffolding, A/B via the env var |
| `GGML_SYCL_ENABLE_TQP_GEMM=2` | same compile gate; s8 dpas body under `TQP_HAS_ESIMD` | none | 0 | s8 fused variant (dpas<8,8,s32,s8>, in-register trellis->s8 codebook decode, per-block s32 rescale `d*sx`): MUL_MAT dense; plus batched mmid expert runs via `mul_mat_tqp_gemm_s8_batched` (grid.z batching, f32 padded src1) | ops gates 222/222 + 333/333 green 2026-12-22 (after the floor(x+0.5) rounding fix, esimd convert float->s8 truncates) | Gyro L pp matrix, PLE on SSD: knob=2 54/95/94 t/s vs knob=0 148/365/352 at pp512/2048/8192 (3.8x slower) | PARKED: decode is compute-bound; revisit only with an amortized device-side s8 weight cache |
| `GGML_SYCL_ENABLE_ESIMD=0/1` | `esimd.hpp` availability (`GGML_SYCL_DMMV_HAS_ESIMD`) | not set by ps1 | 1 | all ESIMD kernels incl. the dmmv decode matvec path | shipped default, suite green | stage A tg 20.9 t/s measured with it ON | keep default |
| `GGML_SYCL_DEBUG=1` | none | not set by ps1 | 0 | verbose per-op/per-kernel logging | n/a | WARNING: floods 292 MB stderr on the 13k-prompt `-sm tensor` run and looks like a hang (1800 s); use the one-shot fprintf markers instead | avoid on big runs |
| `GGML_SYCL_PRIORITIZE_DMMV=1` | none | not set by ps1 | 0 | prefer dmmv over other paths for batched matvec | untouched | untouched | not a project knob |
| `GGML_SYCL_MMID_BATCHED=0/1` | `GGML_SYCL_DNNL` oneDNN build | `-Knob` (builds-sycl.ps1 -Bench) | 1 | C2: expert-bucketed strided-batched oneDNN gemm for MUL_MAT_ID prompt path (TQP5/6/7, ne12>1): whole-tensor f16 dequant + ~1-3 batched gemms per matrix instead of 512 calls | ops gate MUL_MAT_ID type_a=tqp 333/333 green (crash fixed 2026-12-21, see C2 perf verdict) | no hop: within noise of knob=0 (14.2 vs 14.5 pp2048 tensor ub2048); dequant traffic unchanged, launch count collapsed - launch count was not the binding cost | active default, C2; the pp win needs the int8/bf16 traffic cuts below |
| `GGML_SYCL_DNN_BF16_SCRATCH=0/1` | `GGML_SYCL_DNNL` oneDNN build | not set by ps1 | 1 | D7: quantized src0 dequant scratch in bf16 instead of f16 (same XMX rate, half the scratch traffic vs f32); needs bf16 converters for the trellis types (convert.cpp) | ops gate MUL_MAT 222/222 + MUL_MAT_ID 333/333 green 2026-12-21, after the D7 NaN fix (src0/src1 converters were conflated: f32 activations were fed through the src0-type trellis decoder) | not benched standalone (ops-gate-only per bench discipline) | active default (flipped 2026-12-21) |
| `GGML_SYCL_DNN_S8=0/1` | `GGML_SYCL_DNNL` oneDNN build | not set by ps1 | 1 | D8: TQP5/6/7 x f32 MUL_MAT through s8 oneDNN gemm: per-row s8 requant of the trellis rows (per-128 d folded into one row scale, `tqp.hpp`), per-token s8 activations, `row_gemm_s8` with dnnl per-row/per-col scales, f32 dst (s32 dst truncates - probe-verified) | ops gate MUL_MAT 222/222 + MUL_MAT_ID 333/333 green 2026-12-21; layout fixes along the way: c desc must be ld-m col-major, b desc strides {1,k} not tag::ab, c_mem bound to the requested desc not pd.dst_desc() | not benched standalone; cuts weight scratch traffic 2x vs bf16 scratch and unlocks XMX s8 rate for dense linears | active default (flipped 2026-12-21) |
| `GGML_SYCL_ENABLE_OPT=0/1` | none | not set by ps1 | 1 | general SYCL op optimizations | suite green (default) | n/a | shipped default |
| `GGML_SYCL_ENABLE_DNN=0/1` | `GGML_SYCL_DNNL` oneDNN build | not set by ps1 | 1 | oneDNN `row_gemm`/batched gemm for mul_mat (the path C2 accelerates) | suite green | the 237 t/s pp baseline runs on it | keep default, C2 target |
| `GGML_SYCL_ENABLE_MKL_FA=0/1` | oneDNN/MKL build | not set by ps1 | 0 | MKL GEMM flash attention for pp (n_kv >= 1024, GQA/MQA, d %% 64) | upstream default 1 FAILS the FLASH_ATTN_EXT ops gate on Battlemage: ERR ~1.0-1.17 on hsk=256 masked GQA/MQA kv>=1025 (2 failing cases); with =0 the gate is green 3/3 | pp2048/8192 370/348 vs TILE 355/344 but the output is wrong | default OFF 2026-12-22 (broken on BMG), env opt-in |
| `GGML_SYCL_FA_ONEDNN=0/1` | oneDNN build | not set by ps1 | 0 | oneDNN-graph fused SDPA for pp (q >= 32) | FLASH_ATTN_EXT gate green both settings | Gyro L pp512/2048/8192: 201/359/342 vs own TILE 203/355/344 (within noise) plus ~130 s oneDNN graph compile per shape set at startup | default OFF 2026-12-22 (T5 kernel-first: no win, own kernel by default), env opt-in |
| `GGML_SYCL_FA_ONEDNN_MAX_KV=<n>` | oneDNN build | not set by ps1 | 0 (auto) | KV cap where the oneDNN FA path is chosen | green | n/a | untouched |
| `GGML_SYCL_ENABLE_FLASH_ATTN=0/1` | none | not set by ps1 | 1 | master FA switch | green | n/a | shipped default |
| `GGML_SYCL_ENABLE_VMM=0/1` | none | not set by ps1 | 1 | Level-Zero virtual-memory-manager allocations | green | n/a | shipped default |
| `GGML_SYCL_ENABLE_FUSION=0/1` | none | not set by ps1 | 1 | SYCL op fusion | green | n/a | shipped default |
| `GGML_SYCL_ENABLE_GRAPH=0/1` | none | not set by ps1 | 0 | SYCL graph capture (MUL_MAT_ID disables it: host `wait()` in `ggml_sycl_mul_mat_id`) | green | n/a | off by default |
| `GGML_SYCL_USE_LEVEL_ZERO_API=0/1` | none | not set by ps1 | 1 | Level-Zero backend | green | n/a | shipped default |
| `GGML_SYCL_ENABLE_HOST_PINNED_MEM=0/1` | none | not set by ps1 | 1 | pinned host memory | green | n/a | shipped default |
| `GGML_SYCL_USE_ASYNC_MEM_OP=0/1` | none | not set by ps1 | 1 | async memcpy | green | n/a | shipped default |
| `GGML_SYCL_USM_SYSTEM=0/1` | none | not set by ps1 | 0 | system-USM allocations | green | n/a | off by default |
| `GGML_SYCL_DEV_DEBUG=0/1` | none | not set by ps1 | 0 | device-level debug output | n/a | same flood risk as DEBUG | avoid on big runs |
| `GGML_SYCL_MEMTRACE=0/1` + `MEMTRACE_STEP=<n>` | none | not set by ps1 | 0 / 64 | allocation trace | n/a | log volume | diagnostic only |
| `GGML_SYCL_SPARSE_FA=0/1` + `SPARSE_FA_DEBUG` + `SPARSE_FA_MARGIN=<n>` | none | not set by ps1 | 0 / 0 / 256 | sparse flash attention | unvalidated on this fork | untouched | not a project knob |

RESOLVED (gather semantics, 2026.2): the 2026-12-06 `gmat` "ELEMENTS" reading
was a broken-probe artifact (1-lane early-return structure that fastfails, plus
references that ignored unaligned reads). The permanent `gsem4-probe` proves
global ESIMD gathers are BYTES in both 2026.1 and 2026.2 (modes 0/1/2
BYTES-match with a correct unaligned-byte reference). The production kernel copy
in `tqp-dp2-probe` (mode 18, the exact `tqp.cpp` byte-offset gather shapes)
rebuilt with icx 2026.2 gives `bad=0` at k=5/6/7, and the 2026-12-06 ops gates
(222/222 + 333/333) passed on the genuine 2026.2 build with the knob on. So
`tqp.cpp:181`/`:196` need NO element-offset change - applying the retracted fix
would break a correct kernel. SLM gather (D2) is still broken: `gsem4` modes 4/5
return zeros.

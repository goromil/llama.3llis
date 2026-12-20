# tqp-probes - standalone ESIMD ground-truth probes (agentai fork)

Standalone SYCL/ESIMD micro-probes used to bring up the fused TQP dpas kernel
(`ggml/src/ggml-sycl/tqp.cpp`). They are NOT part of cmake or tests/: build and
run them with the scripts here. Findings are recorded in
`private/DESIGN-sycl-tqp-esimd.md`.

Build everything (or one probe):

    .\build-probes.cmd
    .\build-probes.cmd tqp-dp2-probe

Run one probe (sets setvars + SYCL_DEVICE_FILTER=level_zero:gpu; without the
filter the exe dies with RC=-1073741515):

    .\run-probe.cmd tqp-dp2-probe 0

CAUTION: this driver has SYCL exceptions disabled - a faulting kernel dies
SILENTLY with RC=0. "No output" means the kernel crashed, not that it passed.
Probes are written one-step-per-process (a mode arg) so a crash kills only one
variant.

## Probe -> finding map

| probe | what it establishes |
|---|---|
| store-probe.cpp | ESIMD launch + store sanity (modes 1..4: scalar/simd global stores). Baseline for the silent-death behavior. |
| slm-probe.cpp | a sycl::local_accessor is shared across the ESIMD threads of a workgroup (modes with/without barrier). |
| gather-probe4.cpp | BACKEND DEFECT: ESIMD gather through an SLM generic pointer returns ZEROS; gathers from global memory work. |
| gsem4-probe.cpp | GATHER OFFSET SEMANTICS authority: global u32/u16 gathers read BYTE offsets under BOTH 2026.1 and 2026.2 (modes 0/1/2 BYTES-match with an unaligned-byte reference). SLM gather (modes 4/5) returns zeros. N-deduced `gather(ptr,offs)` and u16 stride-4 return zeros (broken codegen, unused in production). Use the symmetric `nd_range<3>` WG form: a 1-lane `nd_range<1>` early-return crashes the host and yields false "elements" readings. |
| slm17-probe.cpp | BACKEND DEFECT: separate local_accessors of the same type in one explicit-simd kernel can alias (same SLM address). Fix: one fused local_accessor split by offset. |
| slm18-probe.cpp | bisection of the real kernel loop skeleton (v0..v5): half/u16 block_store fragments under 64 elements (128B) into SLM via generic pointers are SILENTLY DROPPED by the 2026.1 backend; SLM readback variants fail as expected from the gather defect. Motivation for the register-only operand idiom. |
| dpas-probe5.cpp | dpas operand layout ground truth, one step per run: `xmx::dpas<8,8,float,float,half,half>(C, B, A)`; A (weights) row-major [row][k]; B (tokens) VNNI dword order [k-pair][token], dword index = (k/2)*16 + n; C[m][n] lands at lane position m*16+n; epilogue reads y[n][m]. |
| tqp-dp2-probe.cpp | exact copy of the production fused kernel + host reference decode+gemm. Mode 18 (register-only operands, no SLM staging) is the validated production design: bad=0 on all shapes. Modes 0/1/2 are the earlier SLM-staged variants kept for reference. |

Each probe file starts with a comment block describing its modes and the
expected ("want") values; read that before running.

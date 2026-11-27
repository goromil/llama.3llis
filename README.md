# llama.3llis

Continuation of the **agentionai** fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).

What we add on top of upstream:

- **SYCL backend work** for Intel GPUs, incl. async cross-device copies
- **Split modes** (`-sm layer`, `-sm tensor`): layer split and tensor split across two devices,
  incl. the TP meta device and cross-device allreduce
- **TQ (ternary) quantization** support (TQ1_0/TQ2_0/TQ3_0)
- **PLE / n-gram-on-disk** (`--ngram-on-disk`, `--ple`) so the large `per_layer_token_embd`
  lookup table is read from disk instead of VRAM

Built on upstream's CPU, CUDA, Vulkan and Metal backends. The cross-device handshake
experiments on the Vulkan path (`GGML_VK_AR_EXT_SEMA` / `GGML_VK_AR_MODE`) are experimental
and off by default; see `private/FINDINGS.md` for per-route verdicts.

Status: research/work fork, not upstream-ready.

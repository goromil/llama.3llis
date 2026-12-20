# private/tools/ - fork scripts and probes (agentai fork)

Pattern copied from Strata/private/tools and llama.3nary/private: small
helpers that serve this fork's work only, never upstream. Tag
agentai-private. Build scripts stay at repo root (build-*.ps1); this
folder holds one-offs: env probes, device listers, smoke callers.

Naming: probe_*.py / smoke_*.py / *.ps1 helpers, snake or kebab per
source habit.

SYCL TQP ESIMD project (see private/DESIGN-sycl-tqp-esimd.md):
- builds-sycl.ps1   - build build-sycl (-j 8) + experimental-knob gates
                      (GGML_SYCL_ENABLE_TQP_GEMM default ON), optional -Bench
- run-cli-sycl.ps1  - foreground llama-cli runner (unload 8080, oneAPI env)
- tqp-probes/       - standalone ESIMD ground-truth probes + build/run scripts

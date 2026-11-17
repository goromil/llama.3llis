# PLAN.md - phased plan (agentai fork)

## IMMEDIATE NEXT STEPS (2026-11-17)

1. cd C:\Users\admin\source\ai\agentai\llama.cpp
2. STATE.md refreshed at 11-17 (F6 -> 636f393ad, F7 -> 97e230c8f, both
   committed, neither pushed).
3. Ordered queue:
   1. BACKLOG B8 - spec-decode sub-batch abort under >=2 streams. Needs the
      user's fix choice (candidate A or B) before any code.
   2. macube-tunnel-loop + macube-wifi-loop restore, with macube-strata-loop
      left Disabled. Needs the user's answer on how tunnel-loop interferes
      with strata-loop before any service change.
   3. BACKLOG B7 open part - live 8080 SYCL server lacks the four hunks;
      user-driven build-sycl -Clean + -Portable (incremental blocked,
      relocated tree). Know what backend holds llama-server before any
      install swap.
   4. BACKLOG B2 - ~\.local\llama-vulkan portable refresh, still blocked by
      a dll-holding process since 11-15.
4. When work resumes, read this block first.

## Phase 1: Vulkan build fix (2026-11-15)

- Requirement: build-vulkan.ps1 follows the build-sycl.ps1 template and
  option set; -InstallOnly installs deps; plain run builds.
- Done: rewrite (F2 root cause fixed), -InstallOnly exit 0, full -Clean
  build OK with cl + Ninja (RUNBOOK.md).
- Gate: build-vulkan\bin\llama-cli.exe fresh; .build-info-vulkan.json
  lock present.

## Phase 2: portable refresh (open)

- Stop the Vulkan-server process holding ~\.local\llama-vulkan files
  (user-owned service: ask the user to stop it).
- Rerun: .\build-vulkan.ps1 -Portable (or -InstallOnly -Portable).
- Gate: ggml-vulkan.dll in ~\.local\llama-vulkan newer than build.

## Phase 3: smoke test (open)

- .\run-llama-vulkan.ps1 cli -m <small gguf> -ngl 99 -p "hi" -n 16 -v
- Gate: log shows Vulkan device picked, no "failed to" lines.

## Phase 4: option parity (open)

- Audit build-nv.ps1 / build-gtx.ps1 vs template; log deltas in
  BACKLOG.md item B1. Do not refactor blindly: each keeps backend roots.

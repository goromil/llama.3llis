# private/ - knowledge library (agentai llama.cpp fork)

Durable knowledge base for the agentai llama.cpp fork work. Written so any
future session (human or agent) can restart implementation with zero loss of
acquired knowledge. This folder lives in the private repo only. It is NOT
user-facing product docs.

## Files

| File | What it is |
|---|---|
| STATE.md | Snapshot: environment, deps, binaries, services, log locations. Refresh at each milestone. |
| FINDINGS.md | Research findings with evidence and root causes. Each finding has confidence + open questions. |
| PLAN.md | Phased plan with exact commands. Start at "IMMEDIATE NEXT STEPS". |
| BACKLOG.md | Open items, each with: what / why / how to execute / exit criteria / status. |
| NOTES.md | Constraints, recipes (build/install/run), log semantics, pitfalls. |
| RUNBOOK.md | The exact commands that worked, so a rebuild is reproducible. |
| DESIGN-windows-vulkan-build.md | The Vulkan build design: template from build-sycl.ps1, dep chain, option set. |
| TENSOR-PARALLELISM.md | The `-sm tensor` work: hunks, root causes, test coupling, commit verdict. |

## How to restart work

1. Read NOTES.md first (environment + constraints + recipes).
2. Read STATE.md (what is alive, what is built, what is committed).
3. Read the "IMMEDIATE NEXT STEPS" block in PLAN.md and execute it.
4. Deep-dive findings in FINDINGS.md only when a task needs them.
5. Work BACKLOG.md items in the listed order unless the user redirects.
6. After each milestone: update STATE.md (timestamp), check off BACKLOG.md,
   append anything new to FINDINGS.md. Keep this folder in git.

## Ground rules (from user, never violate)

- User stops/starts macube services. Never kill a PID the user owns.
- No changes to macube service files (services.json, presets). Reading OK.
- `llama-api-keys.txt` untouched.
- All build-*.ps1 scripts follow the build-sycl.ps1 template: common option
  set (-OpenSSL / -OpenSSLRoot / -InstallOnly / -Clean / -Portable), same
  helper functions, same flow. Vulkan specifics replace SYCL specifics only.
- Private fork: we commit directly. No upstream PRs, no reviewer replies,
  no automated pushes on the user's behalf (AGENTS.md).
- ASCII only in code/docs. Concise comments. Assisted-by trailer on commits.
- Scripts and docs for fork work live in private/tools/ and here. Only
  reusable tools go there; one-off test drivers stay in the temp folder
  or as one long inline pwsh line (user ruling, 2026-11-29).

## Benchmark discipline (from user, 2026-11-29, strictly enforce)

- Run llama-cli / llama-bench tests in the FOREGROUND. Never background a
  test while continuing to drive the harness: the harness work (router
  probes, /props pings) reloads the model into the 8080 router mid-test
  and corrupts the measurement. Wait for the test to finish, only then
  continue with anything else.
- Unload the 8080-loaded model ONCE at the start of a test session:
  node private/tools/unload8080.js
  llama-cli / llama-bench cannot unload the router's model themselves.
  Router /models reports state "loaded" (not "running") - the script
  matches loaded/running/loading.
- VRAM on this machine is NEVER sufficient for the big models (user
  ruling). Do not plan around "enough VRAM"; expect fit/CPU split.
- Watch -lm mode in tests: must run -lm none, never fall back to mmap
  (load-time RAM profile differs and skews results).
- After a failed load the llama-server may NOT release host RAM; the user
  restarts it (and may stop Windows DSA services to free RAM). Never kill
  user-owned PIDs; report the situation instead.

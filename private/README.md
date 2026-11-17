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
- Scripts and docs for fork work live in private/tools/ and here.

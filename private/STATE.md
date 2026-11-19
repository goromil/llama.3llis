# STATE.md - snapshot (agentai fork), refreshed 2026-11-15 (pm2)

- Build scripts (all four): -BuildDir option added 11-15. Defaults repointed
  by user 11-16: sycl -> build-sycl, nv -> build-nv, gtx -> build-gtx,
  vulkan -> build-vulkan. All dir refs go
  through $BuildDir (lock, wipe, create, push, portable bin copy, epilog
  hints). Verified: vulkan incremental run + -BuildDir override (InstallOnly
  shows overridden bin path); sycl/nv/gtx -InstallOnly exit 0.

## Environment (deps for Vulkan build)

| Dep | Path | Status |
|---|---|---|
| Vulkan SDK | C:\VulkanSDK\1.4.357.0 (Bin\glslc.exe) | present, winget-installable (Khronos.VulkanSDK) |
| OpenSSL | C:\Program Files\OpenSSL-Win64 | present, winget-installable (ShiningLight.OpenSSL.Dev) |
| VS dev shell | C:\Program Files\Microsoft Visual Studio\18\Professional\Common7\Tools\Launch-VsDevShell.ps1 | present (VS 18 Professional; VS 2022 Professional also present) |
| CMake | C:\Program Files\CMake\bin\cmake.exe | present |
| Ninja | VS 18 IDE extension CMake\Ninja\ninja.exe (on PATH) | present |
| oneAPI | C:\Program Files (x86)\Intel\oneAPI | present (legacy icx-built binaries need it at run time) |

## Build

- Repo root: C:\Users\admin\source\ai\agentai\llama.cpp (private fork, not a
  git repo at this path; workspace root mirrors C:\Users\gorom\...).
- Build scripts: build-vulkan.ps1 (rewritten 11-15 from build-sycl.ps1
  template, MSVC cl + Ninja), build-sycl.ps1 (template reference),
  build-nv.ps1, build-gtx.ps1. build-llama-vulkan.ps1 deleted by user as
  legacy.
- build-vulkan\ : fresh full build 2026-11-15 with cl (MSVC 14.51),
  Ninja, Release, BUILD_SHARED_LIBS=ON, GGML_VULKAN=ON, LLAMA_OPENSSL=ON
  + OPENSSL_ROOT_DIR=OpenSSL-Win64. Lock files: .build-info-vulkan.json
  {"shared_libs":"ON","build_type":"Release","vulkan":"ON"}, .build-info.json
  name=vulkan. Log: C:\Users\admin\AppData\Local\Temp\opencode\build-vulkan-run.log.
- Binaries: build-vulkan\bin\ (llama-cli, llama-server, ggml-vulkan.dll
  76 MB, fresh today). Prior icx-built tree wiped by -Clean.

## Services / portable install

- macube SYCL server in service (user-owned, never kill its PID):
  C:\Users\admin\.local\llama-sycl\llama-server.exe --jinja --numa distribute
  --ui-mcp-proxy --threads 48 --threads-batch 24 --presence-penalty 0.0
  --reasoning-preserve --reasoning-budget 4000 --models-preset
  C:\Users\admin\source\macube\config\local\Models-plus.presets.ini
  --models-max 1 --verbosity 4 --api-key-file
  C:\Users\admin\source\macube\config\local\llama-api-keys.txt --host 0.0.0.0
  --port 8080 -fit on
- Log: C:\Users\admin\source\macube\logs\llama.log
- ~\.local\llama-vulkan\ : holds binaries (locked dll seen: some Vulkan-built
  server process runs from there). ~\.local\bin\ on user PATH;
  run-llama-vulkan.ps1 copied there.
- Model in service logs: "Gyro Coder L", SYCL backend. Restarts in one
  log file are separate PIDs: 51265 (ctx 163840), 57388, 58622, 64128
  (ctx 262144 = current).
- Model bytes: E:\DataVolume\Models\Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0-noPLE\
  ...gguf = 29,575,364,128 B (27.54 GiB). PLE
  C:\DataVolume\Models\Qwen3.8-Flash-Next-PLE-GGUF\
  Qwen3.8-Flash-Next-PLE-IQ4_NL.gguf = 28,800,139,200 B (26.83 GiB),
  EXISTS; D: variant absent. PLE tensor reported unused/ignored for the
  -noPLE main at every boot.

## Host RAM accounting (F5, 11-15)

- Service runs fork defaults for retention: cache_ram_mib = 8192,
  n_ctx_checkpoints = 32, checkpoint_min_step = 8192 (no cache args on the
  start line). Per checkpoint = 112.571 MiB fixed slab (whole hybrid memory
  state, constant across spacings) -> 32 slots ~ 3.6 GiB held per busy slot.
- Observed transient peak ~13.5 GiB pure / ~18-20 GB decimal at
  server_prompt_cache::alloc, plus a 37.2 s in-scheduling stall
  ("prompt cache update took 37219.74 ms"). See FINDINGS F5.
- Logs are held by the running service: pwsh open FAILS ("used by another
  process"); the read tool and grep read them fine.

## Verified today

- build-vulkan.ps1 -InstallOnly -> exit 0, deps detected, portable dirs.
- build-vulkan.ps1 -Clean -> full build OK (see RUNBOOK.md).
- test-recurrent-state-rollback.exe (build-vulkan\bin) -m
  Qwen3.8-27B-UD-Q4_K_XL.gguf -c 256 -ub 32 -ngl 0 -> exit 0, 2m52s, both
  fills: checkpoint restored + split replay matched, nmse 0. Gate-tripping
  archs here: qwen35, qwen35moe, qwen4exp. gemma4 does NOT trip the gate at
  test:525. deepseek41 unsupported in this fork (grep 0) so the DS41 mini
  gguf cannot load. Harness: Temp\opencode\run-rollback.ps1 (-Extra string,
  not array - arrays die against pwsh -File).

## Patch applied (F6, 11-16)

- Files touched: common/common.h, common/common.cpp, tools/server/server-task.h,
  tools/server/server-task.cpp, tools/server/server-context.cpp.
  COMMITTED 11-17 as 636f393ad (not pushed).
- Checkpoint snapshots refcounted (alias not copy) + alloc() counts slot-side
  checkpoint bytes against --cache-ram.
- Green incremental: build-vulkan.ps1 (152 targets), build-sycl.ps1 (205 targets).
  Runtime gate for the patch still owed (see BACKLOG B6).
- Service runs the patched binaries today (user's E2E install done).
- Fixture route is dead on this box: tests/CMakeLists.txt:155 guards the
  archs build + rollback variants behind `NOT WIN32 OR NOT BUILD_SHARED_LIBS`,
  so on Windows/shared both trees have no test-llama-archs target and no
  generated qwen35-dense.gguf. Only test-recurrent-state-rollback.exe is
  built; it needs -m <recurrent/hybrid gguf>.

## Patch applied (F7, 11-16) - qwen4exp -sm tensor gate

- Files touched: src/llama-arch.cpp (drop the qwen4exp sm-tensor
  exclusion), ggml/src/ggml-backend-meta.cpp (max_subgraphs alloc bound +
  generalized handle_bin_bcast + host-view pass-through guards in
  ggml_backend_meta_graph_compute). Four hunks, 21 insertions / 7
  deletions, COMMITTED 11-17 as 97e230c8f "llama : fix tensor split for
  qwen4exp" (Assisted-by: OpenCode, not pushed), atop 636f393ad.
- Gate green on build-vulkan: llama-cli `-sm tensor -fit on -ngl 99
  --ple` on
  Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0-noPLE.gguf -> prefill 62 tok +
  eval 16 tok, coherent output, 15 graphs reused, no AV, no :537 assert
  (Temp/opencode/gate-hunkD6.log). Shared ctest -L main 40/40 exit 0
  (ctest-vk3.log); static FULL test-llama-archs 499/499 with the
  qwen4exp Meta row OK (fixture-full3.log). See private/TENSOR-PARALLELISM.md.
- build-sycl NOT refreshed with these hunks (user rebuilt build-sycl
  04:09Z, which predates the handle_bin_bcast fix 07:21Z); the live
  8080 SYCL server therefore lacks all four. Refreshing it is a
  user-driven -Clean rebuild + portable refresh (BACKLOG B7).
- build-sycl\ is a moved tree: incremental `cmake --build build-sycl`
  regenerates into the old absolute path (...\llama.cpp\build) and ninja
  loops "manifest 'build.ninja' still dirty after 100 tries". A stray
  build\CMakeCache.txt (no build.ninja) exists from such a try. Needs a
  fresh configure before any -BuildDir build-sycl run.

## UI assets (11-19)

- tools/ui/dist staged: 70 files, the b11382 tree, complete per the
  ui-assets predicate. Gitignored (tools/ui/.gitignore:12). Priority 1 at
  ui-assets.cmake:570 so builds never touch the network.
- scripts/ui-assets.cmake fix committed as of 11-19 in 1de4a7898 (+72 / -23):
  missing-asset predicate split out, version_candidates walk back, validate
  the extracted tree before stamping, offline escape in the warning.
- Build gate with zero env vars: .\build-vulkan.ps1 incremental ->
  [761/762] + "Build successful!", build-vulkan\bin linked.
- Caveat: embedded UI reports b11382 in build.json against build 11383.
- `$binDir/` droppings at repo root wiped 11-19 (my single-quoted-path probe
  tree: dist 96 files from bucket latest + dist.tar.gz + stamp keyed
  "ggml-org/llama-ui|$version"). User confirmed the delete.

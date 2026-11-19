# RUNBOOK.md - exact commands that worked (agentai fork)

## Vulkan build, Windows (2026-11-15)

Repo root: C:\Users\admin\source\ai\agentai\llama.cpp

1. Deps only + portable dirs (no build):
       .\build-vulkan.ps1 -InstallOnly
   Result: Vulkan SDK 1.4.357.0 + OpenSSL-Win64 detected, exit 0,
   ~\.local\llama-vulkan + ~\.local\bin created. One dll copy skipped
   (F3: held by running process).

2. Full build (wipe legacy icx tree first):
       .\build-vulkan.ps1 -Clean
   Result: cl.exe MSVC 14.51, Ninja, Release, shared libs,
   GGML_VULKAN=ON, LLAMA_OPENSSL=ON. 762 targets, ggml-vulkan.dll
   76,136,960 bytes, llama-cli/llama-server dated 11-15. Build
   successful. Log:
   C:\Users\admin\AppData\Local\Temp\opencode\build-vulkan-run.log

3. Plain rerun (incremental, lock check):
       .\build-vulkan.ps1
   No config change -> ninja no-op; lock matches name=vulkan.

4. Portable install after build (needs no locked files, B2):
       .\build-vulkan.ps1 -Portable

5. Run:
       .\run-llama-vulkan.ps1 cli -m model.gguf -ngl 99 -v
   Activates oneAPI only when present (B3 smoke pending).

## SYCL service reference (user-owned, read-only)

   C:\Users\admin\.local\llama-sycl\llama-server.exe --jinja --numa distribute --ui-mcp-proxy --threads 48 --threads-batch 24 --presence-penalty 0.0 --reasoning-preserve --reasoning-budget 4000 --models-preset C:\Users\admin\source\macube\config\local\Models-plus.presets.ini --models-max 1 --verbosity 4 --api-key-file C:\Users\admin\source\macube\config\local\llama-api-keys.txt --host 0.0.0.0 --port 8080 -fit on
   Log: C:\Users\admin\source\macube\logs\llama.log

## UI asset provisioning gates, Windows (2026-11-19)

Repo root: C:\Users\admin\source\ai\agentai\llama.cpp
cmake:   C:\Program Files\CMake\bin\cmake.exe
Probe root: C:\Users\admin\AppData\Local\Temp\opencode\uigate (wipe it first)

1. Requested build the bucket does not have (walk back):
       & $cm -D "UI_SOURCE_DIR=$t\empty" -D "UI_BINARY_DIR=$t\b11383" `
           -D "LLAMA_SOURCE_DIR=$root" -D "HF_BUCKET=ggml-org/llama-ui" `
           -D "HF_VERSION=b11383" -D "HF_ENABLED=ON" -D "BUILD_UI=OFF" `
           -D "LLAMA_UI_GZIP=OFF" -P "$root\scripts\ui-assets.cmake"
   Result: sha256 for b11383 denied, resolved b11382, "archive verified
   and extracted", stamp ggml-org/llama-ui|b11383, "UI: embedded 70
   assets", dist 70 files.
   UI_SOURCE_DIR must point at a dir WITHOUT dist/ - tools/ui/dist
   short-circuits it as priority 1.

2. Bucket latest pointer (skewed tree, must be refused):
   Same call, -D "HF_VERSION=latest".
   Result: "missing required asset(s): bundle[hash].js, bundle[hash].css,
   workbox[hash].js", dist wiped to 0 files, no stamp, "no assets
   available" warning, "UI: embedded 0 assets", script returns.

3. Build with the staged tree, no env var set:
       .\build-vulkan.ps1
   Result: [761/762] + "Build successful!", build-vulkan\bin linked
   (llama.dll, llama-common.dll, ggml-vulkan.dll, llama-server.exe).

4. Bucket availability:
       curl.exe -s -I "https://huggingface.co/buckets/ggml-org/llama-ui/resolve/<v>/dist.tar.gz.sha256"
   Result: 404 for b11383, 302 for b11382, 302 for latest.

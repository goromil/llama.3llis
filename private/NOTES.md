# NOTES.md - constraints, recipes, log semantics (agentai fork)

Refresh by append. Do not rewrite wholesale. Timestamp entries.

## Recipes (2026-11-15)

- Vulkan build (deps + build): run at repo root.
    .\build-vulkan.ps1 -InstallOnly        # deps only + portable dirs
    .\build-vulkan.ps1                     # build into build-vulkan\
    .\build-vulkan.ps1 -Clean              # wipe build-vulkan\ + reconfigure
    .\build-vulkan.ps1 -Portable           # after build: copy to ~\.local\llama-vulkan
- Run a vulkan binary (activates oneAPI only when present):
    .\run-llama-vulkan.ps1 cli -m model.gguf -ngl 99
- SYCL server install location (in service): C:\Users\admin\.local\llama-sycl\llama-server.exe
  Service command (macube): see STATE.md "service command".
- oneAPI activation for legacy icx-built binaries: run-llama-vulkan.ps1 does it.

## Constraints

- AGENTS.md: understand every line, minimal changes, concise comments, ASCII.
- build-*.ps1 common template (build-sycl.ps1 is the reference).
- -InstallOnly must exit 0 and leave portable dirs even when nothing installs.

## Log semantics (2026-11-15)

- server slot print_timing lines (this fork): tg = lifetime decode speed
  (n_gen / total gen time). tg_3s = window speed: tokens generated since the
  previous print / (now - previous print), printed once per 3s+ after
  n_gen >= 100. Not speculation. Source: tools/server/server-context.cpp
  print_timings_tg() lines 602-619. See FINDINGS.md F1.

## Pitfalls (2026-11-15)

- Old build-vulkan.ps1 bug: Join-Path '$buildDir' (single-quoted) -> literal
  dir name; WriteAllText threw after configure, before build. Script "did not
  work". Fixed in rewrite. See FINDINGS.md F2.
- build-vulkan\ dir can hold a legacy icx CMakeCache. Reconfigure with cl
  hard-fails (compiler change unsupported). Remedy: rerun with -Clean.
- Setup-PortableInstall Copy-Item fails on a dll held by a running process
  ("used by another process"). Harmless: rest still copies; build later,
  rerun -Portable after server is stopped.
- Windows PowerShell pwsh: scripts copied to ~\.local\bin need Unblock-File
  or Bypass policy (same as sycl notes).
- strdup rule (2026-11-15): no POSIX strdup in first-party code. Heap copy =
  malloc + memcpy (mtmd_stralloc in tools/mtmd, stralloc lambda in
  examples/simple-chat). Null src returns null; call sites map null to -2.

## Pitfalls (2026-11-29)

- SYCL big-model loads need PINNED host RAM for the CPU-resident tensors:
  Gyro L asked for 31.7 GB SYCL_Host at once; with the 8080 child still
  holding its model the alloc fails and load aborts. Check
  '\Memory\Available MBytes' before any big load.
- -ngl 99 + --fit on: common_fit_params aborts ("n_gpu_layers already set
  by user") and then tries to offload everything -> 19 GB single-tensor
  SYCL0 alloc failure. Match the server: do NOT pass -ngl, let fit decide.
- Router /models state is "loaded" (status.value), not "running". Old
  unload helper filtered on "running" and silently unloaded nothing.
- Backgrounding a bench run while the harness keeps probing the router
  reloads the model on 8080 mid-test. Tests run foreground, always
  (README.md ground rules).
- Blank line after every llama.log entry was router-side: child writes
  CRLF, read_output() must strip the '\r' before appending its own '\n'
  (server-models.cpp). See BACKLOG B4.

## UI assets (2026-11-19)

- Zero env-var rule: a build must work with nothing set in the shell. Do NOT
  "fix" UI asset provisioning by telling the user to set HF_UI_VERSION
  (tools/ui/CMakeLists.txt:24-25). Integrate in scripts/ui-assets.cmake
  (version_candidates walk back + validate before stamping) or stage a
  pre-built tree in tools/ui/dist, which is priority 1 at ui-assets.cmake:570
  and needs no network. See FINDINGS F8.
- tools/ui/dist is gitignored (tools/ui/.gitignore:12). Keep dist.tar.gz OUT
  of tools/ui/dist: emit_files embeds every file found there.
- Bucket can lag the build bump: resolve/b11383/dist.tar.gz.sha256 = 404
  while b11382 + latest serve 302. Check with:
  curl.exe -s -I https://huggingface.co/buckets/ggml-org/llama-ui/resolve/<v>/dist.tar.gz.sha256
- `latest` is NOT usable: newer layout tree (96 files) without
  bundle[hash].js/.css and workbox[hash].js. Never embed it.

## Pitfalls (2026-11-19)

- pwsh: '-DUI_BINARY_DIR=$binDir' single-quoted passes literal text; cmake
  makes a `$binDir` dir at repo root. Use double quotes. Droppings live at
  repo root as untracked `$binDir/` until cleaned.

# DESIGN-windows-vulkan-build.md (agentai fork) - build design decisions

## Template source: build-sycl.ps1 (reference)

- Option set, verbatim: -OpenSSL:$bool (default true), -OpenSSLRoot
  (default $env:OPENSSL_ROOT_DIR), -InstallOnly, -Clean, -Portable.
- Flow: header -> InstallOnly branch (install deps, Setup-PortableInstall,
  next-steps, exit 0) -> dep check -> build-info lock (mismatch or
  cross-preset name -> tell user -Clean) -> Clean wipe -> configure ->
  write lock after success configure -> ninja -j 24 build -> Portable ->
  epilog with hints.
- Lock files: build-vulkan\.build-info-vulkan.json (per-config keys) +
  build-vulkan\.build-info.json (name=vulkan, time). Keys: shared_libs,
  build_type, vulkan. Mirrors sycl (.build-info-sycl.json, name=sycl).
- Helpers kept identical to sycl: Get-DefaultOpenSSLRoot,
  Find-OpenSSLRoot, Install-OpenSSL (winget ShiningLight.OpenSSL.Dev),
  Add-UserPathEntry, Write-BuildInfo, Test-BuildInfo,
  Setup-PortableInstall (.local\llama-vulkan, run-llama-vulkan.*).

## Vulkan specifics

- Deps: Vulkan SDK root scan (C:\VulkanSDK, Program Files[ (x86)]\VulkanSDK),
  newest version dir containing Bin\glslc.exe. Sets $env:VULKAN_SDK +
  Bin on PATH. ggml-vulkan cmake consumes VULKAN_SDK (glslc/spirv-opt).
- Winget install path for -InstallOnly: Khronos.VulkanSDK.
- Compiler: MSVC cl via Launch-VsDevShell -Arch amd64
  -SkipAutomaticLocation (vswhere first, fixed paths second). Chosen
  over icx: upstream llama.cpp Vulkan-on-Windows is MSVC + SDK + Ninja;
  icx tree (legacy build-llama-vulkan.ps1) deleted by user as legacy.
  OneAPI stays optional at run time only (run-llama-vulkan.ps1).
- Generator: Ninja only (sycl template hardcodes it; the old
  "Visual Studio 17 2022" fallback is gone).
- CMake args: -G Ninja, -DLLAMA_OPENSSL=$flag, -DGGML_VULKAN=ON,
  -DBUILD_SHARED_LIBS=ON, -DCMAKE_BUILD_TYPE=Release,
  -DOPENSSL_ROOT_DIR when both OpenSSL flag+root resolve. No explicit
  compiler: dev shell puts cl on PATH.
- Configure failure prints -Clean hint (legacy icx CMakeCache cannot
  switch compilers, NOTES pitfall).

## Legacy bugs kept for record (F2)

- Old script: Join-Path '$buildDir' literal (threw before build),
  hardcoded VS 2022 Professional dev shell, generator name mismatch on
  VS 18 machines, no options, no lock.

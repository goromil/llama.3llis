# SYCL build + experimental-knob gate for the TQP ESIMD project (agentai fork).
#
# Builds build-sycl with -j 8 (icx device compiles OOM at -j 24), then gates:
#   1. test-backend-ops MUL_MAT + MUL_MAT_ID, type_a=tqp, on SYCL0
#   2. with -Bench: llama-bench smoke on Gyro L (needs the VRAM window, the
#      8080 router model is unloaded first)
#
# This script sets NO runtime knobs. GGML_SYCL_ENABLE_TQP_GEMM and friends are
# env vars read at process start by the SYCL backend itself; set them in the
# shell BEFORE invoking this script (child processes inherit) or before any
# llama-cli/server/bench run. Unset = backend defaults (fused TQP gemm OFF).
# Knob table with quality/perf results: private/DESIGN-sycl-tqp-esimd.md.
#
# Usage:
#   .\builds-sycl.ps1                  # incremental build + ops gate
#   .\builds-sycl.ps1 -Reconf          # cmake configure first (new .cpp files)
#   .\builds-sycl.ps1 -Bench           # also llama-bench smoke (~5 min + load)
#   .\builds-sycl.ps1 -Bench -Sm tensor -Ub 2048 -Knob 0   # A/B the MMID knob;
#     bench runs with -v so stderr carries the load/offload detail
param(
    [switch]$Reconf,
    [switch]$Bench,
    [string]$Model = 'E:/DataVolume/Models/Qwen3.8-Flash-Next-Gyro-L-TQ3_0-noPLE/Qwen3.8-Flash-Next-Gyro-L-TQ3_0-noPLE.gguf',
    [string]$Sm = 'layer',
    [int]$Ub = 512,
    [string]$Knob = ''
)
$repo = 'C:/Users/gorom/source/ai/agentai/llama.cpp'
$bin = "$repo/build-sycl/bin"
$d = 'C:/Users/admin/AppData/Local/Temp/opencode/'
$setvars = 'C:\Program Files (x86)\Intel\oneAPI\setvars.bat'
$ple = 'E:/DataVolume/Models/Qwen3.8-Flash-Next-PLE-GGUF/Qwen3.8-Flash-Next-PLE-IQ4_NL.gguf'

# import the oneAPI environment (setvars.bat) into this session
$envDump = & $env:ComSpec /c "`"$setvars`" >nul 2>&1 && set"
foreach ($line in $envDump) {
    if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path ('env:' + $matches[1]) -Value $matches[2] }
}
$env:SYCL_DEVICE_FILTER = 'level_zero:gpu'

if ($Reconf) {
    # targeted cache purge so a new oneAPI (setvars PATH) is picked up as the
    # compiler; a full CMakeCache delete would force needless full recompiles.
    # note: dnnl 'latest' still resolves to the 2026.1 component, the 2026.2 kit
    # dnnl.dll is a 0-byte stub (same oneDNN 3.13.2 c852e73 either way)
    Write-Host 'reconfiguring (compiler refresh + file(GLOB) pickup) ...'
    # SYCL_PACKAGE_DIR is the stale one: IntelSYCLConfig REALPATHs the compiler
    # once and caches it; without this purge the old toolchain's includes/libs
    # are used even though icx itself is the new one
    cmake -U 'CMAKE_CXX_COMPILER*' -U 'CMAKE_C_COMPILER*' -U 'CMAKE_LINKER*' `
        -U 'CMAKE_AR*' -U 'CMAKE_CXX_COMPILER_ID*' -U 'CMAKE_CXX_SIMULATE_ID*' `
        -U 'SYCL_INCLUDE_DIR' -U 'SYCL_INCLUDE_SYCL_DIR' -U 'SYCL_LIBRARY*' `
        -U 'SYCL_PACKAGE_DIR' -U 'SYCL_COMPILER*' -U 'IntelSYCL_DIR' `
        -B "$repo/build-sycl"
    # full-feature config, explicit so a fresh cache can never silently drop a feature
    cmake -S $repo -B "$repo/build-sycl" `
        -DGGML_SYCL=ON -DGGML_SYCL_DNN=ON -DGGML_SYCL_F16=ON -DGGML_SYCL_GRAPH=ON `
        -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON -DCMAKE_BUILD_TYPE=Release
    if ($LASTEXITCODE) { Write-Host 'RECONF FAILED'; exit 1 }
}

Write-Host 'building -j 8 ...'
cmake --build "$repo/build-sycl" -j 8
if ($LASTEXITCODE) { Write-Host 'BUILD FAILED'; exit 1 }

function Invoke-OpsGate([string]$op) {
    $out = $d + "builds-sycl-$op.txt"
    & "$bin/test-backend-ops.exe" -b SYCL0 -o $op -p 'type_a=tqp' 2>&1 |
        Tee-Object -FilePath $out | Out-Null
    $line = Select-String -Path $out -Pattern '(\d+)/(\d+) tests passed' | Select-Object -Last 1
    if (-not $line) { Write-Host "OPS GATE $op : NO RESULT LINE (crash?)"; return $false }
    $nums = $line.Matches[0].Groups
    $ok = $nums[1].Value -eq $nums[2].Value
    Write-Host ("OPS GATE {0} : {1}" -f $op, $line.Line.Trim())
    return $ok
}

function Get-RouterLoaded {
    try {
        $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8080/models' -Headers @{Authorization='Bearer AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA='} -TimeoutSec 5
        @($r.data | Where-Object { @('running','loaded','loading') -contains $_.status.value })
    } catch { @() }
}

Write-Host 'unloading 8080 model ...'
node "$repo/private/tools/unload8080.js"
# the router autoloads fast; wait for the free window instead of racing it
$guard = 0
while ((Get-RouterLoaded).Count -gt 0 -and $guard -lt 10) {
    node "$repo/private/tools/unload8080.js" | Out-Null
    $guard++
    Start-Sleep -Seconds 3
}

if (-not (Invoke-OpsGate 'MUL_MAT')) { exit 1 }
if (-not (Invoke-OpsGate 'MUL_MAT_ID')) { exit 1 }

if ($Bench) {
    if ($Knob -ne '') { $env:GGML_SYCL_MMID_BATCHED = $Knob }
    # the model file has no PLE table on disk; --ple is required and implies the
    # on-disk n-gram reader here. llama-bench prompt/gen sizes are -p/-n (NOT -pp).
    # -v puts the load/offload detail into stderr; without it a bad run is undiagnosable
    $out = $d + 'builds-sycl-bench.txt'
    $argLine = @('-m', $Model, '--ple', $ple,
                 '-sm', $Sm, '-ngl', '99', '-fa', 'on', '-lm', 'none',
                 '-b', '2048', '-ub', $Ub,
                 '-r', '1', '-p', '2048', '-n', '128', '-v') -join ' '
    $p = Start-Process -FilePath "$bin/llama-bench.exe" -ArgumentList $argLine `
        -RedirectStandardOutput $out -RedirectStandardError ($d + 'builds-sycl-bench-err.txt') `
        -PassThru -WindowStyle Hidden
    Write-Host ('llama-bench pid=' + $p.Id)
    if (-not $p.WaitForExit(1200000)) { $p.Kill(); Write-Host 'BENCH TIMEOUT'; exit 1 }
    Get-Content $out | Select-Object -Last 6
    $l = Get-RouterLoaded
    if ($l.Count -gt 0) { Write-Host ('WARNING router reloaded during bench: ' + ($l.id -join ',')) }
    Write-Host 'BENCH done'
}
Write-Host 'ALL GATES OK'

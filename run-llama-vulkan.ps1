<#
.SYNOPSIS
    Run a llama.cpp tool from the Vulkan build (agentionai fork).

.DESCRIPTION
    Activates the Intel oneAPI environment when present (legacy icx-built
    binaries link the oneAPI OpenMP runtime there), then runs the requested
    tool with the given arguments.

    Binary lookup order:
      1. ~\.local\llama-vulkan\llama-<tool>.exe   (portable install)
      2. <repo>\build-vulkan\bin\llama-<tool>.exe (in-tree build)
    Tools without a llama- prefix (e.g. ple-quantize) are tried as
    llama-<tool>.exe first, then <tool>.exe.

.EXAMPLE
    .\run-llama-vulkan.ps1 server -m model.gguf -ngl 999
    .\run-llama-vulkan.ps1 bench -m model.gguf
    .\run-llama-vulkan.ps1 ple-quantize in.gguf out.gguf 48
#>
param(
    [Parameter(Position = 0)]
    [string]$Tool,

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$ToolArgs
)

function Import-OneApiEnvironment {
    param(
        [Parameter(Mandatory = $true)]
        [string]$SetvarsPath
    )

    $tempFile = [System.IO.Path]::GetTempFileName()
    Remove-Item $tempFile -Force -ErrorAction SilentlyContinue

    $cmdLine = "call `"$SetvarsPath`" intel64 --force && set > `"$tempFile`""
    & cmd /c $cmdLine
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $tempFile)) {
        return $null
    }

    try {
        return Get-Content $tempFile -ErrorAction Stop
    }
    finally {
        Remove-Item $tempFile -Force -ErrorAction SilentlyContinue
    }
}

if (-not $Tool) {
    Write-Host "usage: run-llama-vulkan.ps1 <tool> [args...]"
    Write-Host "  e.g. run-llama-vulkan.ps1 server -m model.gguf -ngl 999"
    exit 1
}

# ---- locate the executable ----

$repoRoot = $PSScriptRoot
if (-not $repoRoot) {
    $repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
}

$candidates = @()
$portableDir = Join-Path $env:USERPROFILE '.local\llama-vulkan'
if (Test-Path $portableDir) {
    $candidates += Join-Path $portableDir "llama-$Tool.exe"
    $candidates += Join-Path $portableDir "$Tool.exe"
}
$buildBinDir = Join-Path $repoRoot 'build-vulkan\bin'
if (Test-Path $buildBinDir) {
    $candidates += Join-Path $buildBinDir "llama-$Tool.exe"
    $candidates += Join-Path $buildBinDir "$Tool.exe"
}

$exe = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $exe) {
    Write-Host "ERROR: could not find $Tool.exe (looked in ~\.local\llama-vulkan and build-vulkan\bin)"
    Write-Host "Build it first: .\build-vulkan.ps1"
    exit 1
}
Write-Host "Running: $exe"

# ---- oneAPI runtime environment (skip if already active) ----

$oneApiRoot = 'C:\Program Files (x86)\Intel\oneAPI'
$oneApiBin = Join-Path $oneApiRoot 'compiler\latest\bin'
$pathParts = $env:Path -split ';' | ForEach-Object { $_.Trim() }

if ($pathParts -notcontains $oneApiBin) {
    if (-not (Test-Path (Join-Path $oneApiRoot 'setvars.bat'))) {
        Write-Host "NOTE: oneAPI not found at $oneApiRoot; MSVC-built binaries need no extra runtime."
        $skipOneApi = $true
    }
    if (-not $skipOneApi) {
        Write-Host 'Activating oneAPI environment...'
        $oneApiEnv = Import-OneApiEnvironment -SetvarsPath (Join-Path $oneApiRoot 'setvars.bat')
        if (-not $oneApiEnv) {
            Write-Host 'ERROR: Failed to activate oneAPI environment via setvars.bat'
            exit 1
        }
        foreach ($line in $oneApiEnv) {
            if ($line -match '^([^=]+)=(.*)$') {
                [Environment]::SetEnvironmentVariable($matches[1], $matches[2])
            }
        }
    }
}

# ---- run ----

Push-Location (Split-Path $exe)
try {
    & $exe @ToolArgs
}
finally {
    Pop-Location
}
exit $LASTEXITCODE

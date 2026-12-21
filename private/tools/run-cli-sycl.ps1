# Foreground llama-cli runner (SYCL build): starts the cli with the oneAPI environment, captures out/err, kills on timeout.
# Usage: .\run-cli-sycl.ps1                        # Gyro L layer-split smoke test
#        .\run-cli-sycl.ps1 -Model <gguf> -CliArgs @('-sm','tensor',...) -TimeoutSec 1200
param(
    [string]$Model = 'E:/DataVolume/Models/Qwen3.8-Flash-Next-Gyro-L-TQ3_0-noPLE/Qwen3.8-Flash-Next-Gyro-L-TQ3_0-noPLE.gguf',
    # string[] works when dot-sourcing; `pwsh -File` joins arrays into ONE string
    # ("a,b,c"), so accept a single string here too - the split below fixes both
    $CliArgs = @('-sm', 'layer', '-ngl', '99', '-fa', 'on', '-lm', 'none', '-c', '16384', '--ngram-on-disk', '-p', 'hi', '-n', '4', '--temp', '0'),
    [string[]]$Stdin = @('/exit'),
    [string]$Out = 'run-cli-sycl',
    [int]$TimeoutSec = 150,
    [switch]$NoUnload
)
$d = 'C:/Users/admin/AppData/Local/Temp/opencode/'
$exe = 'C:/Users/gorom/source/ai/agentai/llama.cpp/build-sycl/bin/llama-cli.exe'
$setvars = 'C:\Program Files (x86)\Intel\oneAPI\setvars.bat'

if ($CliArgs -isnot [array]) { $CliArgs = @($CliArgs -split ',') }

# the router reloads its model on 8080 mid-test; free the VRAM right before starting unless opted out
if (-not $NoUnload) {
    Write-Host 'unloading 8080 model ...'
    node 'C:/Users/gorom/source/ai/agentai/llama.cpp/private/tools/unload8080.js'
}

# the cli needs the oneAPI runtime DLLs; import setvars.bat's environment into this session, then start the cli directly
$envDump = & $env:ComSpec /c "`"$setvars`" >nul 2>&1 && set"
foreach ($line in $envDump) {
    if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path ('env:' + $matches[1]) -Value $matches[2] }
}

# the cli stays interactive while stdin stays open; feed it the prompts plus /exit so it exits on its own
$inFile = $d + $Out + '-in.txt'
[IO.File]::WriteAllText($inFile, ($Stdin -join "`n") + "`n")

$sw = [Diagnostics.Stopwatch]::StartNew()
# Start-Process does not quote arguments containing spaces, so quote them here
$argLine = (@('-m', $Model) + $CliArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
$p = Start-Process -FilePath $exe -ArgumentList $argLine `
    -RedirectStandardInput $inFile `
    -RedirectStandardOutput ($d + $Out + '-out.txt') `
    -RedirectStandardError ($d + $Out + '-err.txt') `
    -PassThru -WindowStyle Hidden
Write-Host ('pid=' + $p.Id)
$exited = $p.WaitForExit($TimeoutSec * 1000)
$sw.Stop()
Write-Host ('exited=' + $exited + ' elapsed=' + [math]::Round($sw.Elapsed.TotalSeconds, 1) + 's')
if (-not $exited) {
    $p.Kill()
    Write-Host 'killed'
}

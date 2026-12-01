# Foreground llama-cli runner (Vulkan build): starts the cli, captures out/err, kills on timeout.
# Usage: .\run-cli-vulkan.ps1                       # Gyro Coder L layer-split smoke test
#        .\run-cli-vulkan.ps1 -Model <gguf> -CliArgs @('-sm','tensor',...) -TimeoutSec 900
param(
    [string]$Model = 'E:/DataVolume/Models/Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0/Qwen3.8-Flash-Next-Gyro-Coder-L-TQ3_0.gguf',
    [string[]]$CliArgs = @('-sm', 'layer', '-ngl', '99', '-fa', 'on', '-c', '16384', '--ngram-on-disk', '-p', 'hi', '-n', '4', '--temp', '0'),
    [string[]]$Stdin = @('/exit'),
    [string]$Out = 'run-cli-vulkan',
    [int]$TimeoutSec = 150
)
$d = 'C:/Users/admin/AppData/Local/Temp/opencode/'
$exe = 'C:/Users/gorom/source/ai/agentai/llama.cpp/build-vulkan/bin/llama-cli.exe'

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

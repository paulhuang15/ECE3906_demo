$ErrorActionPreference = 'Stop'
$processFile = Join-Path $PSScriptRoot 'logs/demo-server-process.json'
if (-not (Test-Path -LiteralPath $processFile)) { Write-Host 'No managed background preview. For a terminal launch, press Ctrl+C in its window.'; exit 0 }
$record = Get-Content -LiteralPath $processFile -Raw | ConvertFrom-Json
$demoPid = [int]$record.pid
$expectedScript = (Join-Path $PSScriptRoot 'serve.py').Replace('\','/').ToLowerInvariant()
$process = Get-CimInstance Win32_Process -Filter "ProcessId = $demoPid"
if (-not $process) { Write-Host 'Preview already stopped.'; exit 0 }
$command = [string]$process.CommandLine
if (-not $command.Replace('\','/').ToLowerInvariant().Contains($expectedScript)) { throw 'PID does not match this project service; refusing to stop it.' }
Stop-Process -Id $demoPid -ErrorAction Stop
Remove-Item -LiteralPath $processFile
Write-Host 'Project preview stopped.'

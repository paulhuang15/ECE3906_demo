param([string]$RunName = ('formal_' + (Get-Date -Format 'yyyyMMdd_HHmmss')), [string]$Config = 'configs/motor_load_ti.yaml')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonExe = if ($env:TI_DEMO_PYTHON) { $env:TI_DEMO_PYTHON } else { 'C:\ece3906\.conda-ti310\python.exe' }
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$taskCache = Join-Path $PSScriptRoot '.cache'
foreach ($folder in @('tmp','matplotlib','torch','tvm_test_data')) { New-Item -ItemType Directory -Force -Path (Join-Path $taskCache $folder) | Out-Null }
$env:TEMP = Join-Path $taskCache 'tmp'
$env:TMP = $env:TEMP
$env:MPLCONFIGDIR = Join-Path $taskCache 'matplotlib'
$env:TORCH_HOME = Join-Path $taskCache 'torch'
$env:TVM_TEST_DATA_ROOT_PATH = Join-Path $taskCache 'tvm_test_data'
$env:TEST_DATA_ROOT_PATH = $env:TVM_TEST_DATA_ROOT_PATH
$env:TOPHUB_LOCATION = 'NONE'
$env:XDG_CACHE_HOME = $taskCache
function Invoke-CheckedPython([string[]]$Arguments) {
    & $pythonExe -B @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Stage failed (exit $LASTEXITCODE): $Arguments" }
}
Invoke-CheckedPython @('scripts/check_environment.py')
Invoke-CheckedPython @('scripts/prepare_data.py')
Invoke-CheckedPython @('scripts/verify_data_loader.py')
& $pythonExe -B scripts/run_ti.py --config $Config --run-name $RunName
$pipelineCode = $LASTEXITCODE
if ($pipelineCode -notin @(0, 2)) { throw "TI launcher failed (exit $pipelineCode); refusing to reuse any previous status." }
$statusPath = Join-Path $PSScriptRoot "logs/$RunName.status.json"
if (-not (Test-Path -LiteralPath $statusPath)) { throw 'TI pipeline did not produce status evidence.' }
$runStatus = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
if ($runStatus.stages.float_training -ne 'passed' -or $runStatus.stages.tinpu_qat -ne 'passed') { throw "TI training/quantization failed. Read $statusPath" }
$runDirectory = $runStatus.run_root
$decodePath = Join-Path $runDirectory 'training/quantization/output_decode.json'
if (-not (Test-Path -LiteralPath $decodePath)) { throw "Missing verified output decoding metadata: $decodePath" }
Invoke-CheckedPython @('scripts/evaluate.py','--run-dir',$runDirectory,'--status',$statusPath,'--decode',$decodePath,'--model-id',$RunName)
Invoke-CheckedPython @('-m','unittest','discover','-s','tests','-v')
Invoke-CheckedPython @('scripts/verify_delivery.py')
if ($pipelineCode -ne 0) { Write-Warning "PC demo packaged; TI compilation still incomplete. Read $statusPath"; exit 2 }
Write-Host "Built and verified $RunName. Start with start_demo.cmd. Board execution requires separate hardware validation."

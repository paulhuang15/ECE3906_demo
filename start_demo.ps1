param([int]$Port = 8767, [switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonExe = if ($env:TI_DEMO_PYTHON) { $env:TI_DEMO_PYTHON } else { 'C:\ece3906\.conda-ti310\python.exe' }
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'TI Python not found. Set TI_DEMO_PYTHON to its python.exe.' }
Set-Location -LiteralPath $projectRoot
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$taskCache = Join-Path $projectRoot '.cache'
foreach ($folder in @('tmp', 'matplotlib', 'torch', 'tvm_test_data')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $taskCache $folder) | Out-Null
}
$env:TEMP = Join-Path $taskCache 'tmp'
$env:TMP = $env:TEMP
$env:MPLCONFIGDIR = Join-Path $taskCache 'matplotlib'
$env:TORCH_HOME = Join-Path $taskCache 'torch'
$env:TVM_TEST_DATA_ROOT_PATH = Join-Path $taskCache 'tvm_test_data'
$env:TEST_DATA_ROOT_PATH = $env:TVM_TEST_DATA_ROOT_PATH
$env:TOPHUB_LOCATION = 'NONE'
$env:XDG_CACHE_HOME = $taskCache
$arguments = @('-B', (Join-Path $projectRoot 'serve.py'), '--port', "$Port")
if (-not $NoBrowser) { $arguments += '--open-browser' }
& $pythonExe @arguments
exit $LASTEXITCODE

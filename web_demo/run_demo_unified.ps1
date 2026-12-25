$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path '.venv_unified\Scripts\python.exe')) {
    throw 'The isolated .venv_unified runtime is not available. See DEPLOYMENT_REMOTE_INFERENCE.md.'
}
if ($env:SECURECREDITS_JEPA_SERVICE_URL) {
    throw 'This script starts the direct unified runtime. Clear SECURECREDITS_JEPA_SERVICE_URL or use run_demo_remote.ps1.'
}
& .\.venv_unified\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

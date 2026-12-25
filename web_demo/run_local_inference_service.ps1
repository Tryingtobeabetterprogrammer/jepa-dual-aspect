$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

if (-not $env:SECURECREDITS_JEPA_SERVICE_TOKEN -or $env:SECURECREDITS_JEPA_SERVICE_TOKEN.Length -lt 32) {
    throw 'Set SECURECREDITS_JEPA_SERVICE_TOKEN from a secret store; minimum length is 32 characters.'
}
if (-not (Test-Path '.venv_phase4\Scripts\python.exe')) {
    throw 'The existing .venv_phase4 model environment was not found.'
}
$env:SECURECREDITS_JEPA_SERVICE_HOST = '127.0.0.1'
$env:SECURECREDITS_JEPA_SERVICE_PORT = '8091'
& .\.venv_phase4\Scripts\python.exe .\web_demo\inference_service\standalone_server.py

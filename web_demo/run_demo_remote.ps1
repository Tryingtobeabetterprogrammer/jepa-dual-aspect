$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not $env:SECURECREDITS_JEPA_SERVICE_URL) {
    throw 'Set SECURECREDITS_JEPA_SERVICE_URL to a loopback URL or trusted HTTPS inference endpoint.'
}
if (-not $env:SECURECREDITS_JEPA_SERVICE_TOKEN -or $env:SECURECREDITS_JEPA_SERVICE_TOKEN.Length -lt 32) {
    throw 'Set SECURECREDITS_JEPA_SERVICE_TOKEN from a secret store; minimum length is 32 characters.'
}
if (-not (Test-Path '.venv\Scripts\python.exe')) {
    throw 'The existing web_demo .venv is missing. Use the documented web requirements setup first.'
}
& .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

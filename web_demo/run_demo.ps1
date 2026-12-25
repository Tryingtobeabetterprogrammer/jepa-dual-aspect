$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $Root
Set-Location $RepoRoot

$WebPython = Join-Path $Root '.venv\Scripts\python.exe'
$ModelPython = Join-Path $RepoRoot '.venv_phase4\Scripts\python.exe'
if (-not (Test-Path $WebPython)) { throw 'The web runtime is missing. See web_demo\README.md.' }
if (-not (Test-Path $ModelPython)) { throw 'The model runtime is missing. See web_demo\DEPLOYMENT_REMOTE_INFERENCE.md.' }

# Keep web and model imports in separate processes. This uses the documented
# authenticated loopback service and the existing model environment.
$OldUrl = $env:SECURECREDITS_JEPA_SERVICE_URL
$OldToken = $env:SECURECREDITS_JEPA_SERVICE_TOKEN
$OldHost = $env:SECURECREDITS_JEPA_SERVICE_HOST
$OldPort = $env:SECURECREDITS_JEPA_SERVICE_PORT
$OldPythonPath = $env:PYTHONPATH
$TokenBytes = New-Object byte[] 32
[System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($TokenBytes)
$ServiceToken = -join ($TokenBytes | ForEach-Object { $_.ToString('x2') })
$ServiceProcess = $null
try {
    $env:SECURECREDITS_JEPA_SERVICE_TOKEN = $ServiceToken
    $env:SECURECREDITS_JEPA_SERVICE_HOST = '127.0.0.1'
    $env:SECURECREDITS_JEPA_SERVICE_PORT = '8091'
    $env:SECURECREDITS_JEPA_SERVICE_URL = 'http://127.0.0.1:8091'
    $env:PYTHONPATH = if ($OldPythonPath) { "$RepoRoot$([System.IO.Path]::PathSeparator)$OldPythonPath" } else { $RepoRoot }

    $ServiceProcess = Start-Process -FilePath $ModelPython `
        -ArgumentList @('web_demo\inference_service\standalone_server.py') `
        -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru

    $Health = $null
    for ($Attempt = 0; $Attempt -lt 30; $Attempt++) {
        if ($ServiceProcess.HasExited) { throw 'The local JEPA service stopped during startup.' }
        try {
            $Health = Invoke-RestMethod -Uri 'http://127.0.0.1:8091/health' `
                -Headers @{ Authorization = "Bearer $ServiceToken" } -TimeoutSec 2
            break
        } catch { Start-Sleep -Seconds 1 }
    }
    if (-not $Health) { throw 'The local JEPA service did not become healthy on 127.0.0.1:8091.' }
    if (-not $Health.model_runtime.dependencies_present) {
        throw 'The model service cannot find its required inference dependencies.'
    }

    Set-Location $Root
    & $WebPython -m uvicorn app.main:app --host 127.0.0.1 --port 8000
} finally {
    if ($ServiceProcess -and -not $ServiceProcess.HasExited) {
        Stop-Process -Id $ServiceProcess.Id -Force
    }
    $env:SECURECREDITS_JEPA_SERVICE_URL = $OldUrl
    $env:SECURECREDITS_JEPA_SERVICE_TOKEN = $OldToken
    $env:SECURECREDITS_JEPA_SERVICE_HOST = $OldHost
    $env:SECURECREDITS_JEPA_SERVICE_PORT = $OldPort
    $env:PYTHONPATH = $OldPythonPath
}

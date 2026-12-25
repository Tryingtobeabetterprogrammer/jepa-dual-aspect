# SecureCredits remote JEPA service

## Runtime findings on this Windows host

- `web_demo/.venv` contains FastAPI/uvicorn/httpx but no Torch, PyG, pandas, NumPy, or NetworkX.
- `.venv_phase4` contains Python 3.11.9, `torch==2.15.0+cpu`, `torch-geometric==2.8.1`, pandas 3.1.1, NumPy 2.4.6, and NetworkX 3.6.1. The model dependencies imported and actual inference ran in this environment.
- A new isolated `web_demo/.venv_unified` was created with the model and web dependencies. Its first combined import attempt saw an Application Control block on a pandas native DLL. Subsequent independent import probes and a full direct inference experiment succeeded in that same environment. No policy, DLL, or security settings changed.
- The latest multi-window experiment used this unified runtime directly. An authenticated loopback sidecar fallback was also exercised with FastAPI in `web_demo/.venv` and inference in `.venv_phase4`; see the separate timestamped evidence folder.

## Local Windows unified runtime

From the project root, start the app:

```powershell
.\web_demo\run_demo_unified.ps1
```

Open `http://127.0.0.1:8000`. On the monitoring dashboard, request assessments and view actual model outputs alongside RO-TDM decisions. The original `run_demo.ps1` remains the web-only option.

## Optional split-process Windows fallback

Open two PowerShell windows from the project root. Set the same random 64-character secret from an approved secret manager in each. Keep the service bound to loopback.

Window 1:

```powershell
$env:SECURECREDITS_JEPA_SERVICE_TOKEN = '<same secret>'
.\web_demo\run_local_inference_service.ps1
```

Window 2:

```powershell
$env:SECURECREDITS_JEPA_SERVICE_URL = 'http://127.0.0.1:8091'
$env:SECURECREDITS_JEPA_SERVICE_TOKEN = '<same secret>'
.\web_demo\run_demo_remote.ps1
```

The website backend sends only its persisted event window to the authenticated model service. The model service does not receive browser requests directly. Missing service configuration, bad credentials, timeouts, malformed output, and model errors produce no threat score and no RO-TDM decision.

## Approved Linux deployment

Use a private Linux host or approved research VM that can read the existing checkpoint, trained heads, source modules, and medium split CSVs. Keep the website and inference service on the same private host or connect them through an authenticated TLS endpoint.

```bash
python3.11 -m venv .venv-jepa-service
source .venv-jepa-service/bin/activate
python -m pip install --upgrade pip
# Install the CPU or GPU PyTorch build approved for this host from the official PyTorch selector.
python -m pip install torch
python -m pip install -r web_demo/requirements-unified.txt
export SECURECREDITS_JEPA_SERVICE_TOKEN="$(openssl rand -hex 32)"
uvicorn web_demo.inference_service.main:app --host 127.0.0.1 --port 8091
```

Set the FastAPI website process to `SECURECREDITS_JEPA_SERVICE_URL=http://127.0.0.1:8091` only when both processes are on the same host. For a remote host, terminate TLS at a trusted reverse proxy, keep the inference service private behind it, and set the website URL to `https://<private-inference-host>`. Configure `SECURECREDITS_JEPA_SERVICE_TOKEN` in both processes through the host's secret manager. The client rejects non-HTTPS remote URLs. Never expose the service without the bearer token or put the token in a notebook, URL, browser code, or log.

The inference service loads the existing epoch 10 checkpoint and trained heads strictly through `ActualJEPAInferenceService`. It does not train. RO-TDM still executes in the SecureCredits backend after the authenticated response is validated.

## Lockdown and recovery policy

Once the actual RO-TDM decision places an account in LOCKDOWN, subsequent assessments cannot silently de-escalate it. An authenticated operator must explicitly approve recovery using the monitoring dashboard's administrator recovery action or `POST /api/monitoring/recover`. Recovery writes an audit/action/event record, sets the account to NOMINAL, and does not restore revoked sessions. The user must log in again, which triggers a fresh assessment. The separate manual security-state controls remain visibly TEST MODE.

## Research limits

SecureCredits activity is synthetic and is mapped as a proxy onto the original process/endpoint graph schema. The trained model was not fit or calibrated on web financial events. RO-TDM thresholds remain experimental and unvalidated. A high model score or blocked demo transfer is not evidence of production cybersecurity effectiveness.

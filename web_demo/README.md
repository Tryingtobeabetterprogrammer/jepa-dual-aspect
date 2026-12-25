# SecureCredits with Dual-Aspect Graph-JEPA (research integration)

SecureCredits is a local fictional-credit demo. The optional JEPA integration converts persisted app events to a graph, restores the existing epoch 10 checkpoint and trained governance heads, and records actual inference. A separate repeated-behavior gate controls which effective scores reach the existing RO-TDM `TrustDegradationModel`, whose decisions are enforced on backend transfer routes.

This is an experimental research demonstration. It is not production fraud or cybersecurity validation. The trained model was fitted on synthetic host/process behavior graphs, not financial web application traces. The event-to-graph adapter is therefore a transparent domain-transfer proxy; scores and thresholds are not calibrated or scientifically validated for SecureCredits.

## Run the web application with actual local inference

From the project root, start the default local launcher:

```powershell
.\web_demo\run_demo_unified.ps1
```

Open <http://127.0.0.1:8000>. `run_demo.ps1` starts the web app and model in separate local processes, generates a temporary bearer token for their loopback connection, and stops the model process when the web server exits. `run_demo_unified.ps1` runs both in the web environment; use it when that environment can load the PyTorch runtime. `run_demo_remote.ps1` is for a separately configured inference service. The split runtime setup is documented in `DEPLOYMENT_REMOTE_INFERENCE.md`.

Demo accounts:

| User | Password | Use |
|---|---|---|
| `alice_demo` | `AliceDemo!2026` | Account and transfers |
| `bob_demo` | `BobDemo!2026` | Account and transfers |
| `monitor_demo` | `MonitorDemo!2026` | Monitoring, on-demand assessment, and manual TEST MODE controls |

Alice and Bob start with 1000 fictional credits. Do not reuse these demo passwords outside this local demo.

## Model/runtime requirements

The inference service imports PyTorch and project model modules lazily. The main FastAPI app remains usable when JEPA dependencies are missing or blocked; in that case assessments are recorded with `model_unavailable`, score fields stay null, RO-TDM is skipped, and model unavailability alone does not lock accounts or deny transfers. The model loader does not change or bypass Windows security policy; if a DLL is blocked, it returns an explicit unavailable result. A direct import check in the current session is required before claiming a Windows runtime works.

Actual inference requires Python 3.11/3.12, PyTorch/PyTorch-Geometric, pandas, NumPy, and NetworkX. `requirements-jepa.txt` includes the non-Torch packages and never installs or replaces PyTorch. On this host, `web_demo/.venv` has website dependencies and `.venv_phase4` has the existing CPU model runtime. The isolated `web_demo/.venv_unified` later passed independent import probes and the full direct multi-window experiment. One earlier combined import saw an Application Control pandas-DLL block; no policy or DLL settings changed. The authenticated loopback sidecar and Linux deployment alternatives are documented in `DEPLOYMENT_REMOTE_INFERENCE.md`.

The service uses only these existing project artifacts:

- `outputs/jepa_medium_node/checkpoints/checkpoint_epoch_0010.pt`
- `outputs/jepa_medium_node/governance_heads.pt`
- `src/` model, graph, sampling, and checkpoint code
- `data/expanded_v12/medium/{train,val,test}/*.csv` read-only, to reproduce the HGT relation metadata ordering used by the original inference script

Checkpoint loading uses the repository's `CheckpointManager.load_checkpoint` with strict state-dict loading (the default). Both trained heads are restored with `strict=True`. There is no training path or random-weight fallback. The service refuses to score when restoration, graph construction, sampling, output validation, or entity alignment fails.

## Website event mapping and limitations

`app/jepa_adapter.py` maps supported app events onto the existing `Process --CALLS_API--> System` relation, which was verified in the medium training split relation union. Per-account `Process` nodes represent SecureCredits endpoint proxies; `System` nodes represent demo accounts. The threat/identity heads score the account-bound Process context node when selected, otherwise the account's System context node if the unchanged sampler selected that node. The selected node type and ID are recorded; neither sampler output nor model predictions are forced. Both types were part of the original node-level head training. The existing 39-wide feature encoder is reused, including identity-feature zeroing from `scripts/train_jepa.py`, the full sorted trained relation metadata, the ATT-LPA sampler, and seed 42.

Fields the website does not collect are explicit: integrity uses the encoder's `<UNK>` bucket, and the temporary device schema token is removed before device-count features are calculated; payload bytes use zero only as a schema-required missing-value placeholder (transfer amount is never treated as bytes); the legacy schema's suspicious/risk label fields are neutral placeholders and are excluded from model inputs. Unauthenticated actors are omitted from actor-count features. The identity head is asked for the demo account's claimed Human class; that is a research score, not identity verification. App action strings are retained in metadata, but the trained HGT does not consume action or edge attributes. Anonymous login failures without an account association are not assigned to an account graph. Operator TEST MODE controls are excluded from inference inputs and remain visibly labeled.

## RO-TDM and enforcement

The raw scores from the actual trained threat and identity heads are always persisted and displayed. Because the checkpoint was trained on synthetic host/process graphs rather than SecureCredits activity, a raw score alone cannot change account state. RO-TDM receives gated scores only after a repeated, account-linked behavior burst is present in the preceding five minutes:

- 5 failed password attempts for the account;
- 3 failed or held transfer attempts, each at least 80% of the current balance; or
- 3 account-attributed unauthorized requests.

When one of these signals is active, the effective RO-TDM threat score is at least `0.85`, while the raw JEPA threat and assurance scores remain visible in the monitoring record. Without a qualifying signal, the effective threat and assurance inputs are `0.0` and `1.0`, so ordinary sign-ins and page reads cannot degrade an account due to an uncalibrated model output. The operator assessment table shows the separate behavior gate and its counts. These are demonstration rules, not a validated fraud detector.

The control-plane defaults remain risk threshold `0.45` and lockdown threshold `0.95`. They are experimental and unvalidated; they are configurable with:

- `SECURECREDITS_JEPA_RISK_THRESHOLD`
- `SECURECREDITS_JEPA_LOCKDOWN_THRESHOLD`
- `SECURECREDITS_PDP_REACHABLE` (`1` or `0`; `0` lets the existing RO-TDM policy enter ISLAND when appropriate)

When an actual RO-TDM decision reaches LOCKDOWN, the backend persists the state/audit/action, revokes all current target-account sessions, and rejects direct transfer API requests. LOCKDOWN remains sticky across later assessments until an authenticated operator explicitly approves recovery through `/api/monitoring/recover`; recovery is audited and never restores revoked sessions. The user must sign in again for a fresh assessment. Existing manual operator state controls remain TEST MODE and are not model predictions; their LOCKDOWN action also revokes sessions for separate enforcement tests.

Model unavailable, malformed graph input, uncertain sampler/output, and invalid governance configuration are recorded distinctly. These states have no score and no RO-TDM decision and do not independently trigger lockdown.

## Monitoring

The operator dashboard shows runtime dependency status, raw JEPA scores, the separate behavior-gate evidence, RO-TDM state/permission, reason, recent events, session revocation details, explicitly marked TEST MODE actions, and administrator-approved recovery. The operator can request an assessment of the last 80 persisted account-associated events. `GET /health` reports configuration and dependency presence without importing Torch.

The operator page also refreshes recent source-IP activity every five seconds while open. Website events record the directly connected client IP (forwarded headers are not trusted) and the associated account/user ID where known. Account reads, transaction-history reads, logins, and transfer actions each trigger a fresh JEPA assessment. IP ratings group recent events by IP and display the maximum linked raw JEPA threat score and associated RO-TDM state. The checkpoint itself scores the account event graph; IP is an attribution/grouping field, not a model input, so the IP rating is an aggregate of linked account scores rather than an IP-specific prediction. Account state escalation still requires the separate repeated-behavior gate. Old events created before this feature have no IP attribution.

## Configuration and new integration files

- `app/jepa_adapter.py`: transparent event-to-graph field mapping and diagnostics.
- `app/jepa_inference.py`: lazy strict loader and inference-only execution.
- `app/ro_tdm_integration.py`: persisted RO-TDM decisions, state audit, and LOCKDOWN session revocation.
- `requirements-jepa.txt`: optional non-Torch inference dependencies.
- `tests/test_jepa_integration.py`: adapter, relation-order, fail-safe, and enforcement tests.

Existing source model code, training data, checkpoint, and trained heads are unchanged.

## Tests

Run in this directory:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The tests include explicit TEST MODE fixtures for state and recovery control flow. They do not stand in for model-triggered lockdown. Genuine multi-window inference results are in the timestamped evidence folder below.


## Unified and split inference runtime

Use `run_demo_unified.ps1` to run website and model in one environment. For remote inference, Linux can run `web_demo.inference_service.main` behind a trusted TLS proxy; the Windows backend authenticates with `app/remote_jepa.py`, which rejects scores that do not identify the epoch 10 checkpoint. Actual multi-window API results are preserved in the timestamped `EVIDENCE/LIVE_DEMO/SECURECREDITS_UNIFIED_E2E_*` folder.

The integration tests include test-fixture-only coverage for sticky LOCKDOWN and administrator recovery. Those fixtures verify control flow; they are not model-triggered lockdown evidence.

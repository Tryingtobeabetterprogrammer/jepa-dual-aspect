# SecureCredits TRM dashboard repair report

## Root cause

Port 8001 was correctly configured to use the isolated `review_demo.sqlite3`, but `serve_review_dashboard.py` called the main `create_app()` factory. That factory always serves `web_demo/templates/index.html` and `web_demo/static/`, so port 8001 intentionally inherited the SecureCredits application page. There was no distinct monitoring frontend. The monitoring API was present and already enforced the operator role.

The project files are at `web_demo/templates/index.html` and `web_demo/static/{app.js,styles.css}`; the requested `web_demo/app/templates/` and `web_demo/app/static/` paths do not exist.

## Repair

Kept the main application and its routes intact. The review server now removes only its own root-page route, serves a dedicated TRM Monitor HTML/CSS/JS at `/`, and retains the same protected `/api/monitoring` and authentication routes from `create_app()`. The monitor has separate static assets and a dedicated `securecredits_review_session` cookie, which prevents same-host cookies on ports 8000 and 8001 from replacing each other. The server asserts that its database path is the isolated review database and refuses to point at the regular project database.

The page renders its account cards and assessment table from live authenticated API data. It does not contain hardcoded scores. Actual model class, assurance, prediction loss, RO-TDM state, transfer decision, account posture, recent events, and security actions are shown. Manual controls are not present on this monitor page.

## Verification results

- Port 8000: HTTP 200, title `SecureCredits | Research Demo`.
- Port 8001: HTTP 200, title `TRM Monitor | SecureCredits Review`; its HTML differs from port 8000. Its dedicated JS and CSS assets both return HTTP 200.
- Port 8001 monitoring authorization: anonymous GET `/api/monitoring` returned 401; Alice authentication succeeded but monitoring returned 403; `monitor_demo` authentication succeeded and the review monitoring API returned 200.
- The operator response initially contained the isolated account set `abnormal_demo`, `alice_demo`, and `bob_demo`, and 12 assessment rows. A later non-operator authorization probe logged Alice in on the review service, adding two genuine login/session assessments; the current API therefore returns 14 rows (6 for Alice and 8 for `abnormal_demo`). The current latest Alice actual assessment is threat 0.002045765984803438, assurance 0.9918085932731628, JEPA loss 0.36510470509529114, predicted class 0, NOMINAL, allow. The original scenario's post-transfer score remains recorded in the preserved scenario result as threat 0.0021330511663109064, assurance 0.9904439449310303, loss 0.3623461127281189. Latest `abnormal_demo` row is the post-denial follow-up: threat 0.512741208076477, assurance 0.48162126541137695, JEPA loss 0.3483624756336212, predicted class 1, DEGRADED, deny. The five failed-login windows are present in the recent assessment rows and each scored threat 0.827441930770874, assurance 0.17254965007305145, JEPA loss 0.3279181122779846. The actual transfer authorization used the preceding failed-login assessment and returned HTTP 403; the 0.5127 result was recorded after that response. No LOCKDOWN occurred.
- Existing SecureCredits suite: **20 passed, 1 skipped, 1 warning**. The skip is the existing test that deliberately does not run real inference as a unit test; the warning is Starlette's TestClient/httpx deprecation notice. Tests included transfer and authorization paths.
- Dashboard JS syntax check (`node --check`) passed. Live HTML, JS, CSS, login, authorization, and database-backed monitoring responses were checked over HTTP.

## Database isolation and preserved artifacts

- Port 8001 app database path: `EVIDENCE/LIVE_DEMO/SECURECREDITS_TWO_SCENARIO_20261202_173417/review_demo.sqlite3`.
- Regular database: `web_demo/database/securecredits.sqlite3`. Its SHA-256 before the repair/test run was `55792ced530012d6c5bca53e83a8f7bb33d6ae3dc5c70a191dbe79cf17313f06`; after tests and verification it was identical. The test invocation guarded the module-level app initialization so tests used temporary databases and did not initialize the regular database.
- Existing `scenario_results.json` SHA-256 remains `e8c30dffaa040b728cd6903a07998718adb35de42d1fb30b4f904304de716402`.
- Epoch 10 checkpoint SHA-256 before and after: `b11f4cf2cf45a49e884f70b130cb098677d8f110b4b6e67b3c812c972eff10d0`.
- Trained governance heads SHA-256 before and after: `a5e83d6365663b8379b24e40c806508693ba36ebe0e23df6f31efff474ff84cc`.
- No model, checkpoint, heads, thresholds, synthetic data, or recorded experiment results were changed.

## Files changed or added

- Modified `EVIDENCE/LIVE_DEMO/SECURECREDITS_TWO_SCENARIO_20261202_173417/serve_review_dashboard.py`.
- Added `EVIDENCE/LIVE_DEMO/SECURECREDITS_TWO_SCENARIO_20261202_173417/monitoring_dashboard.html`.
- Added `EVIDENCE/LIVE_DEMO/SECURECREDITS_TWO_SCENARIO_20261202_173417/monitor_static/monitor.css`.
- Added `EVIDENCE/LIVE_DEMO/SECURECREDITS_TWO_SCENARIO_20261202_173417/monitor_static/monitor.js`.
- Added `EVIDENCE/LIVE_DEMO/SECURECREDITS_TWO_SCENARIO_20261202_173417/dashboard_repair_http_verification.json`.
- Added this `DASHBOARD_REPAIR_REPORT.md`.

The original SecureCredits HTML/CSS/JS and application backend were not changed.

## Launch commands

From the project root, start the SecureCredits application on port 8000:

```powershell
.\web_demo\run_demo_unified.ps1
```

Start the separate TRM monitor on port 8001 in another PowerShell window:

```powershell
.\web_demo\.venv_unified\Scripts\python.exe .\EVIDENCE\LIVE_DEMO\SECURECREDITS_TWO_SCENARIO_20261202_173417\serve_review_dashboard.py
```

Open <http://127.0.0.1:8000> for SecureCredits and <http://127.0.0.1:8001> for the isolated TRM Monitor. The monitor login is `monitor_demo` / `MonitorDemo!2026`.

## Limitations

This remains a research demo on synthetic host/process-trained weights mapped to SecureCredits events. The previously observed legitimate-login and failed-login score equality is preserved and shown; it does not establish behavior discrimination. The backend policy decision and its transfer enforcement are displayed separately from model class. A browser screenshot could not be captured in this tool session, so the distinct page was verified by live HTTP content/title and asset responses rather than a visual browser capture.

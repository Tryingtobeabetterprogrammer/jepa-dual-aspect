from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from app.jepa_inference import ActualJEPAInferenceService
from app.live_jepa import ActualLiveJEPAService
from app.main import create_app
from conftest import ModelUnavailableTestService, login


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORIG_CKPT = PROJECT_ROOT / "outputs/jepa_medium_node/checkpoints/checkpoint_epoch_0010.pt"
ORIG_HEADS = PROJECT_ROOT / "outputs/jepa_medium_node/governance_heads.pt"


class TailCalibrationAppJEPADouble:
    """Explicit test double exercising sub-threshold and marginal normal-tail RO-TDM mapping."""

    def __init__(self, *, loss: float, anomaly_score: float, p99_loss: float = 0.02, max_loss: float = 0.04):
        self.loss = float(loss)
        self.anomaly_score = float(anomaly_score)
        self.p99_loss = float(p99_loss)
        self.max_loss = float(max_loss)

    def runtime_status(self):
        return {
            "configured": True,
            "checkpoint": "TEST_FIXTURE_APP_JEPA",
            "checkpoint_present": True,
            "dependencies_present": True,
            "missing_dependencies": [],
            "inference_loaded": True,
            "load_error": None,
            "alert_percentile_threshold": 0.99,
        }

    def score_account(self, account_user_id, events, account_balance=1000, *, now=None):
        tamper_present = any(
            e.get("event_type") == "unauthorized_credit_modification_attempt" for e in events
        )
        anomaly = self.anomaly_score if tamper_present else 0.15
        loss = self.loss if tamper_present else 0.0015
        alert = anomaly >= 0.99
        return {
            "status": "scored",
            "prediction_loss": loss,
            "anomaly_score": anomaly,
            "alert_threshold": 0.99,
            "anomaly": alert,
            "signal": "ALERT" if alert else "NORMAL",
            "calibration_p99_loss": self.p99_loss,
            "calibration_max_loss": self.max_loss,
            "model": "SecureCredits JEPA event-window predictor (test double)",
            "checkpoint": "TEST_FIXTURE_APP_JEPA",
            "checkpoint_sha256": "test-fixture-sha256",
            "artifact": "TEST FIXTURE",
            "version": 2,
        }


def _account_row(db_path: Path, username: str) -> tuple[int, str]:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT a.balance, a.security_state FROM accounts a JOIN users u ON u.id=a.user_id WHERE u.username=?",
            (username,),
        ).fetchone()
        return int(row[0]), str(row[1])
    finally:
        conn.close()


def _make_real_app(tmp_path: Path, name: str):
    return create_app(
        tmp_path / name,
        jepa_service=ActualJEPAInferenceService(PROJECT_ROOT),
        live_jepa_service=ActualLiveJEPAService(PROJECT_ROOT),
    )


def test_normal_transactions_and_heavy_browsing_do_not_false_positive_lockdown(tmp_path):
    app = _make_real_app(tmp_path, "normal-heavy.sqlite3")
    with TestClient(app) as alice:
        # One typo password before signing in, then heavy dashboard refreshes + normal transfers + logout/login.
        bad = alice.post("/api/login", json={"username": "alice_demo", "password": "wrong-once"})
        assert bad.status_code == 401
        login(alice, "alice_demo", "AliceDemo!2026")

        for _ in range(10):
            acct = alice.get("/api/account")
            assert acct.status_code == 200
            assert acct.json()["security_state"] == "NOMINAL"
            hist = alice.get("/api/transactions")
            assert hist.status_code == 200

        t1 = alice.post("/api/transfers", json={"destination_username": "bob_demo", "amount": 25})
        assert t1.status_code == 200
        assert t1.json()["transfer_permitted"] is True
        t2 = alice.post("/api/transfers", json={"destination_username": "bob_demo", "amount": 50})
        assert t2.status_code == 200

        # Multi-login/logout cycles must remain NOMINAL.
        for _ in range(2):
            assert alice.post("/api/logout").status_code == 200
            alice.cookies.clear()
            login(alice, "alice_demo", "AliceDemo!2026")
            assert alice.get("/api/account").json()["security_state"] == "NOMINAL"

        # Issuing 2 inspection codes during 21+ UI refreshes must remain strictly < 0.70 (NOMINAL).
        for _ in range(11):
            assert alice.get("/api/account").status_code == 200
            assert alice.get("/api/transactions").status_code == 200
        assert alice.post("/api/inspection/code", json={}).status_code == 200
        assert alice.post("/api/inspection/code", json={}).status_code == 200
        post_insp = alice.get("/api/account")
        assert post_insp.status_code == 200
        post_insp_data = post_insp.json()
        assert post_insp_data["security_state"] == "NOMINAL"
        assert post_insp_data["jepa_assessment"]["jepa_anomaly_score"] < 0.70
        assert post_insp_data["jepa_assessment"]["effective_threat_score"] == 0.0

        # Full available balance hold stays NOMINAL (policy hold, not JEPA lockdown).
        held = alice.post("/api/transfers", json={"destination_username": "bob_demo", "amount": 925})
        assert held.status_code == 202
        assert held.json()["held"] is True
        post_hold = alice.get("/api/account")
        assert post_hold.status_code == 200
        assert post_hold.json()["security_state"] == "NOMINAL"
        assert _account_row(app.state.db_path, "alice_demo") == (925, "NOMINAL")
        assert _account_row(app.state.db_path, "bob_demo") == (1075, "NOMINAL")


def test_unauthorized_credit_claim_rejected_and_triggers_real_jepa_ro_tdm_lockdown(tmp_path):
    orig_ckpt_hash = hashlib.sha256(ORIG_CKPT.read_bytes()).hexdigest()
    orig_heads_hash = hashlib.sha256(ORIG_HEADS.read_bytes()).hexdigest()

    app = _make_real_app(tmp_path, "credit-claim-lockdown.sqlite3")
    with TestClient(app) as alice, TestClient(app) as operator:
        login(alice, "alice_demo", "AliceDemo!2026")
        assert alice.get("/api/account").json()["balance"] == 1000

        tamper = alice.post("/api/credits/claim", json={
            "requested_credits": 5000,
            "claim_type": "client_balance_override",
            "simulated_devtools_attack": True,
        })
        assert tamper.status_code == 403, tamper.text
        body = tamper.json()
        assert body["ok"] is False
        assert body["rejected"] is True
        assert body["balance_modified"] is False
        assert body["current_balance"] == 1000
        assert body["event_type"] == "unauthorized_credit_modification_attempt"
        assert body["account_security_state"] == "LOCKDOWN"
        assert body["session_revoked"] is True

        assessment = body["jepa_assessment"]
        assert assessment["status"] == "scored"
        assert assessment["jepa_prediction_loss"] is not None
        assert assessment["jepa_anomaly_score"] >= 0.99
        assert assessment["effective_threat_score"] >= 0.95
        assert assessment["effective_assurance_score"] <= 0.05
        assert assessment["governance_state"] == "LOCKDOWN"
        assert assessment["decision_allowed"] is False

        # Balance unchanged, Alice locked out & revoked, Bob unaffected.
        assert _account_row(app.state.db_path, "alice_demo") == (1000, "LOCKDOWN")
        assert _account_row(app.state.db_path, "bob_demo") == (1000, "NOMINAL")
        assert alice.get("/api/account").status_code == 401
        assert alice.post("/api/login", json={"username": "alice_demo", "password": "AliceDemo!2026"}).status_code == 423

        # Verify event, audit transition, model identity, and lockdown reason.
        conn = sqlite3.connect(app.state.db_path)
        conn.row_factory = sqlite3.Row
        try:
            evt = conn.execute(
                "SELECT * FROM events WHERE id=?", (body["event_id"],)
            ).fetchone()
            assert evt is not None
            assert evt["event_type"] == "unauthorized_credit_modification_attempt"
            audit = conn.execute(
                "SELECT * FROM security_state_audit WHERE new_state='LOCKDOWN' ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            assert audit is not None
            audit_meta = json.loads(audit["metadata"])
            assert audit_meta["trigger_event_id"] == body["event_id"]
            assert audit_meta["assessment_id"] == assessment["id"]
            assert audit_meta["model_identity"]["app_jepa_checkpoint"]
            assert audit_meta["model_identity"]["app_jepa_checkpoint_sha256"]
            assert audit_meta["model_identity"]["graph_checkpoint_sha256"] == orig_ckpt_hash
            assert audit_meta["reason"]
            assert audit_meta["test_mode"] is False
        finally:
            conn.close()

        # Verify monitoring dashboard exposes the event, all 4 metrics, decision, and reason.
        login(operator, "monitor_demo", "MonitorDemo!2026")
        mon = operator.get("/api/monitoring")
        assert mon.status_code == 200
        mon_data = mon.json()
        assert any(e["id"] == body["event_id"] and e["event_type"] == "unauthorized_credit_modification_attempt"
                   for e in mon_data["recent_events"])
        row = next(a for a in mon_data["latest_assessments"] if a["id"] == assessment["id"])
        assert row["jepa_prediction_loss"] is not None
        assert row["jepa_anomaly_score"] >= 0.99
        assert row["effective_threat_score"] >= 0.95
        assert row["effective_assurance_score"] <= 0.05
        assert row["governance_state"] == "LOCKDOWN"
        assert row["decision_allowed"] is False

    assert hashlib.sha256(ORIG_CKPT.read_bytes()).hexdigest() == orig_ckpt_hash
    assert hashlib.sha256(ORIG_HEADS.read_bytes()).hexdigest() == orig_heads_hash


def test_tampered_transfer_fields_rejected_without_balance_modification(tmp_path):
    app = _make_real_app(tmp_path, "tampered-transfer.sqlite3")
    with TestClient(app) as alice:
        login(alice, "alice_demo", "AliceDemo!2026")
        tamper = alice.post("/api/transfers", json={
            "destination_username": "alice_demo",
            "amount": 5000,
            "source_username": "bob_demo",
            "balance_override": 999999,
            "bypass_authorization": True,
            "simulated_devtools_attack": True,
        })
        assert tamper.status_code == 403, tamper.text
        body = tamper.json()
        assert body["rejected"] is True
        assert body["balance_modified"] is False
        assert body["current_balance"] == 1000
        assert body["event_type"] == "unauthorized_credit_modification_attempt"
        assert body["account_security_state"] == "LOCKDOWN"
        assert body["session_revoked"] is True
        assert _account_row(app.state.db_path, "alice_demo") == (1000, "LOCKDOWN")
        assert _account_row(app.state.db_path, "bob_demo") == (1000, "NOMINAL")


def test_marginal_and_subthreshold_scores_do_not_force_lockdown(tmp_path):
    # Case 1: Below 0.70 stays NOMINAL with zero effective threat.
    app_low = create_app(
        tmp_path / "low-risk.sqlite3",
        jepa_service=ActualJEPAInferenceService(PROJECT_ROOT),
        live_jepa_service=TailCalibrationAppJEPADouble(loss=0.004, anomaly_score=0.65),
    )
    with TestClient(app_low) as alice:
        login(alice, "alice_demo", "AliceDemo!2026")
        resp = alice.post("/api/credits/claim", json={"requested_credits": 500})
        assert resp.status_code == 403
        assert resp.json()["account_security_state"] == "NOMINAL"
        assert resp.json()["jepa_assessment"]["effective_threat_score"] == 0.0
        assert resp.json()["session_revoked"] is False

    # Case 2: 0.70-0.89 maps cleanly to ELEVATED (no LOCKDOWN).
    app_elevated = create_app(
        tmp_path / "elevated-risk.sqlite3",
        jepa_service=ActualJEPAInferenceService(PROJECT_ROOT),
        live_jepa_service=TailCalibrationAppJEPADouble(loss=0.015, anomaly_score=0.78),
    )
    with TestClient(app_elevated) as alice:
        login(alice, "alice_demo", "AliceDemo!2026")
        resp = alice.post("/api/credits/claim", json={"requested_credits": 500})
        assert resp.status_code == 403
        body = resp.json()
        assert body["account_security_state"] == "ELEVATED"
        assert body["session_revoked"] is False
        assert 0.45 <= body["jepa_assessment"]["effective_threat_score"] < 0.80

    # Case 3: >= 0.90 (including exact 0.90 boundary and 0.94) triggers automatic LOCKDOWN via RO-TDM.
    for score, tag in ((0.90, "lock90"), (0.94, "lock94")):
        app_lock = create_app(
            tmp_path / f"{tag}.sqlite3",
            jepa_service=ActualJEPAInferenceService(PROJECT_ROOT),
            live_jepa_service=TailCalibrationAppJEPADouble(loss=0.025, anomaly_score=score),
        )
        with TestClient(app_lock) as alice:
            login(alice, "alice_demo", "AliceDemo!2026")
            resp = alice.post("/api/credits/claim", json={"requested_credits": 500})
            assert resp.status_code == 403
            body = resp.json()
            assert body["account_security_state"] == "LOCKDOWN"
            assert body["session_revoked"] is True
            assert body["jepa_assessment"]["effective_threat_score"] >= 0.95
            assert _account_row(app_lock.state.db_path, "alice_demo") == (1000, "LOCKDOWN")


def test_real_model_graded_escalation_before_lockdown(tmp_path):
    # Moderate real anomalies (0.70-0.89) step into ELEVATED without forcing LOCKDOWN,
    # whereas >= 0.90 anomalies trigger automatic LOCKDOWN.
    app = _make_real_app(tmp_path, "graded-real.sqlite3")
    with TestClient(app) as bob, TestClient(app) as alice:
        login(alice, "alice_demo", "AliceDemo!2026")
        # 3 wrong password attempts on Bob -> ELEVATED (< 0.90, not LOCKDOWN yet).
        for _ in range(3):
            assert bob.post("/api/login", json={"username": "bob_demo", "password": "wrong"}).status_code == 401
        assert _account_row(app.state.db_path, "bob_demo")[1] == "ELEVATED"
        # 2 more failures (5 total) -> >= 0.90 LOCKDOWN.
        for _ in range(2):
            assert bob.post("/api/login", json={"username": "bob_demo", "password": "wrong"}).status_code == 401
        assert _account_row(app.state.db_path, "bob_demo")[1] == "LOCKDOWN"
        assert _account_row(app.state.db_path, "alice_demo")[1] == "NOMINAL"


def test_admin_recovery_clears_incident_window_for_clean_relogin(tmp_path):
    app = _make_real_app(tmp_path, "recovery-clean.sqlite3")
    with TestClient(app) as alice, TestClient(app) as operator:
        login(alice, "alice_demo", "AliceDemo!2026")
        tamper = alice.post("/api/credits/claim", json={"requested_credits": 5000})
        assert tamper.status_code == 403
        assert tamper.json()["account_security_state"] == "LOCKDOWN"

        login(operator, "monitor_demo", "MonitorDemo!2026")
        rec = operator.post("/api/monitoring/recover", json={
            "username": "alice_demo",
            "reason": "Administrator reviewed DevTools demo incident and approved recovery",
        })
        assert rec.status_code == 200
        assert _account_row(app.state.db_path, "alice_demo") == (1000, "NOMINAL")

        # Fresh login immediately after recovery stays NOMINAL and normal transfers work.
        fresh_alice = TestClient(app)
        login(fresh_alice, "alice_demo", "AliceDemo!2026")
        acct = fresh_alice.get("/api/account")
        assert acct.status_code == 200
        assert acct.json()["security_state"] == "NOMINAL"
        xfer = fresh_alice.post("/api/transfers", json={"destination_username": "bob_demo", "amount": 20})
        assert xfer.status_code == 200
        assert _account_row(app.state.db_path, "alice_demo") == (980, "NOMINAL")


def test_credit_claim_requires_auth_csrf_and_non_operator(tmp_path):
    app = create_app(tmp_path / "auth-claim.sqlite3", jepa_service=ModelUnavailableTestService())
    with TestClient(app) as client, TestClient(app) as operator:
        assert client.post("/api/credits/claim", json={"requested_credits": 100}).status_code == 401
        login(client, "alice_demo", "AliceDemo!2026")
        saved_csrf = client.headers.pop("X-CSRF-Token")
        assert client.post("/api/credits/claim", json={"requested_credits": 100}).status_code == 403
        client.headers["X-CSRF-Token"] = saved_csrf

        # Fail-safe when model unavailable: request still rejected, balance unchanged, no LOCKDOWN.
        resp = client.post("/api/credits/claim", json={"requested_credits": 100})
        assert resp.status_code == 403
        assert resp.json()["balance_modified"] is False
        assert resp.json()["jepa_assessment"]["status"] == "model_unavailable"
        assert resp.json()["account_security_state"] == "NOMINAL"

        login(operator, "monitor_demo", "MonitorDemo!2026")
        assert operator.post("/api/credits/claim", json={"requested_credits": 100}).status_code == 403

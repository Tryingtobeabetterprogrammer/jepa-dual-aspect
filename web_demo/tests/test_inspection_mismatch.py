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
WEB_CKPT = PROJECT_ROOT / "outputs/securecredits_web_jepa/checkpoint_v1.pt"


class DeterministicAppJEPADouble:
    """Explicit test double to test both high-anomaly and sub-threshold RO-TDM outcomes."""

    def __init__(self, *, anomaly_score: float, prediction_loss: float = 0.0085, threshold: float = 0.99):
        self.anomaly_score = float(anomaly_score)
        self.prediction_loss = float(prediction_loss)
        self.threshold = float(threshold)

    def runtime_status(self):
        return {
            "configured": True,
            "checkpoint": "TEST_FIXTURE_APP_JEPA",
            "checkpoint_present": True,
            "dependencies_present": True,
            "missing_dependencies": [],
            "inference_loaded": True,
            "load_error": None,
            "alert_percentile_threshold": self.threshold,
        }

    def score_account(self, account_user_id, events, account_balance=1000, *, now=None):
        mismatch_present = any(e.get("event_type") == "inspection_code_mismatch" for e in events)
        anomaly = self.anomaly_score if mismatch_present else 0.25
        loss = self.prediction_loss if mismatch_present else 0.0009
        alert = anomaly >= self.threshold
        return {
            "status": "scored",
            "prediction_loss": loss,
            "anomaly_score": anomaly,
            "alert_threshold": self.threshold,
            "anomaly": alert,
            "signal": "ALERT" if alert else "NORMAL",
            "model": "SecureCredits JEPA event-window predictor (test double)",
            "checkpoint": "TEST_FIXTURE_APP_JEPA",
            "checkpoint_sha256": "test-fixture-sha256",
            "artifact": "TEST FIXTURE",
            "version": 1,
        }


def _db_account_state(db_path: Path, username: str) -> str:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(
            "SELECT a.security_state FROM accounts a JOIN users u ON u.id=a.user_id WHERE u.username=?",
            (username,),
        ).fetchone()[0]
    finally:
        conn.close()


def _make_real_app(tmp_path: Path, name: str = "real-inspection.sqlite3"):
    return create_app(
        tmp_path / name,
        jepa_service=ActualJEPAInferenceService(PROJECT_ROOT),
        live_jepa_service=ActualLiveJEPAService(PROJECT_ROOT),
    )


def test_normal_inspection_code_verification_for_alice_and_bob(tmp_path):
    app = _make_real_app(tmp_path, "normal-verify.sqlite3")
    with TestClient(app) as alice, TestClient(app) as bob:
        login(alice, "alice_demo", "AliceDemo!2026")
        issued = alice.post("/api/inspection/code", json={})
        assert issued.status_code == 200, issued.text
        issued_data = issued.json()
        assert issued_data["code"].startswith("INSP-")
        assert issued_data["single_use"] is True
        assert issued_data["owner_username"] == "alice_demo"

        # Account isolation: Bob cannot see Alice's issued codes.
        login(bob, "bob_demo", "BobDemo!2026")
        assert bob.get("/api/inspection/codes").json()["codes"] == []

        verified = alice.post("/api/inspection/verify", json={"code": issued_data["code"]})
        assert verified.status_code == 200, verified.text
        body = verified.json()
        assert body["ok"] is True
        assert body["verified"] is True
        assert body["outcome"] == "verified"
        assert body["account_security_state"] == "NOMINAL"
        assert body["session_revoked"] is False

        assessment = body["jepa_assessment"]
        assert assessment["status"] == "scored"
        assert assessment["jepa_prediction_loss"] is not None
        assert assessment["jepa_anomaly_score"] is not None
        assert assessment["effective_threat_score"] == 0.0
        assert assessment["effective_assurance_score"] == 1.0
        assert assessment["governance_state"] == "NOMINAL"

        # Bob generates and verifies his own code normally too.
        bob_issued = bob.post("/api/inspection/code", json={})
        assert bob_issued.status_code == 200
        bob_verified = bob.post("/api/inspection/verify", json={"code": bob_issued.json()["code"]})
        assert bob_verified.status_code == 200
        assert bob_verified.json()["outcome"] == "verified"
        assert _db_account_state(app.state.db_path, "alice_demo") == "NOMINAL"
        assert _db_account_state(app.state.db_path, "bob_demo") == "NOMINAL"


def test_expired_inspection_code_is_rejected_for_alice_and_bob(tmp_path):
    app = _make_real_app(tmp_path, "expired.sqlite3")
    with TestClient(app) as alice, TestClient(app) as bob:
        login(alice, "alice_demo", "AliceDemo!2026")
        issued = alice.post("/api/inspection/code", json={}).json()

        conn = sqlite3.connect(app.state.db_path)
        try:
            conn.execute(
                "UPDATE inspection_codes SET expires_at='2020-01-01T00:00:00+00:00' WHERE id=?",
                (issued["code_id"],),
            )
            conn.commit()
        finally:
            conn.close()

        expired_alice = alice.post("/api/inspection/verify", json={"code": issued["code"]})
        assert expired_alice.status_code == 410, expired_alice.text
        assert expired_alice.json()["outcome"] == "expired"
        assert expired_alice.json()["account_security_state"] == "NOMINAL"
        assert _db_account_state(app.state.db_path, "alice_demo") == "NOMINAL"

        # Bob issuing and submitting an expired own code also rejects without forcing LOCKDOWN.
        login(bob, "bob_demo", "BobDemo!2026")
        bob_issued = bob.post("/api/inspection/code", json={}).json()
        conn = sqlite3.connect(app.state.db_path)
        try:
            conn.execute(
                "UPDATE inspection_codes SET expires_at='2020-01-01T00:00:00+00:00' WHERE id=?",
                (bob_issued["code_id"],),
            )
            conn.commit()
        finally:
            conn.close()
        expired_bob = bob.post("/api/inspection/verify", json={"code": bob_issued["code"]})
        assert expired_bob.status_code == 410
        assert expired_bob.json()["outcome"] == "expired"
        assert _db_account_state(app.state.db_path, "bob_demo") == "NOMINAL"


def test_repeated_code_use_is_rejected_as_replay(tmp_path):
    app = _make_real_app(tmp_path, "replay.sqlite3")
    with TestClient(app) as alice, TestClient(app) as bob:
        login(alice, "alice_demo", "AliceDemo!2026")
        issued = alice.post("/api/inspection/code", json={}).json()
        first = alice.post("/api/inspection/verify", json={"code": issued["code"]})
        assert first.status_code == 200

        second_alice = alice.post("/api/inspection/verify", json={"code": issued["code"]})
        assert second_alice.status_code == 409, second_alice.text
        assert second_alice.json()["outcome"] == "replay"
        assert second_alice.json()["verified"] is False

        login(bob, "bob_demo", "BobDemo!2026")
        second_bob = bob.post("/api/inspection/verify", json={"code": issued["code"]})
        assert second_bob.status_code == 409
        assert second_bob.json()["outcome"] == "replay"


def test_wrong_account_mismatch_does_not_force_lockdown_when_below_policy(tmp_path):
    # Sub-policy anomaly (0.65 < 0.70) must remain NOMINAL with zero effective threat.
    app = create_app(
        tmp_path / "sub-threshold.sqlite3",
        jepa_service=ActualJEPAInferenceService(PROJECT_ROOT),
        live_jepa_service=DeterministicAppJEPADouble(anomaly_score=0.65, prediction_loss=0.0021),
    )
    with TestClient(app) as alice, TestClient(app) as bob:
        login(alice, "alice_demo", "AliceDemo!2026")
        alice_code = alice.post("/api/inspection/code", json={}).json()["code"]

        login(bob, "bob_demo", "BobDemo!2026")
        mismatch = bob.post("/api/inspection/verify", json={"code": alice_code})
        assert mismatch.status_code == 403, mismatch.text
        body = mismatch.json()
        assert body["outcome"] == "mismatch"
        assert body["account_security_state"] == "NOMINAL"
        assert body["session_revoked"] is False

        assessment = body["jepa_assessment"]
        assert assessment["jepa_prediction_loss"] == 0.0021
        assert assessment["jepa_anomaly_score"] == 0.65
        assert assessment["effective_threat_score"] == 0.0
        assert assessment["effective_assurance_score"] == 1.0
        assert _db_account_state(app.state.db_path, "bob_demo") == "NOMINAL"
        assert _db_account_state(app.state.db_path, "alice_demo") == "NOMINAL"

    # ELEVATED-band anomaly (0.72 in [0.70, 0.89]) escalates to ELEVATED without forcing LOCKDOWN.
    app_elevated = create_app(
        tmp_path / "elevated-threshold.sqlite3",
        jepa_service=ActualJEPAInferenceService(PROJECT_ROOT),
        live_jepa_service=DeterministicAppJEPADouble(anomaly_score=0.72, prediction_loss=0.015),
    )
    with TestClient(app_elevated) as alice2, TestClient(app_elevated) as bob2:
        login(alice2, "alice_demo", "AliceDemo!2026")
        alice_code2 = alice2.post("/api/inspection/code", json={}).json()["code"]
        login(bob2, "bob_demo", "BobDemo!2026")
        mismatch2 = bob2.post("/api/inspection/verify", json={"code": alice_code2})
        assert mismatch2.status_code == 403
        body2 = mismatch2.json()
        assert body2["account_security_state"] == "ELEVATED"
        assert body2["session_revoked"] is False
        a2 = body2["jepa_assessment"]
        assert 0.45 <= a2["effective_threat_score"] < 0.80
        assert _db_account_state(app_elevated.state.db_path, "bob_demo") == "ELEVATED"
        assert _db_account_state(app_elevated.state.db_path, "alice_demo") == "NOMINAL"


def test_wrong_account_mismatch_real_jepa_and_ro_tdm_lockdown_with_audit(tmp_path):
    orig_ckpt_hash = hashlib.sha256(ORIG_CKPT.read_bytes()).hexdigest()
    orig_heads_hash = hashlib.sha256(ORIG_HEADS.read_bytes()).hexdigest()
    assert WEB_CKPT.is_file()

    app = _make_real_app(tmp_path, "real-mismatch-lockdown.sqlite3")
    with TestClient(app) as alice, TestClient(app) as bob, TestClient(app) as operator:
        login(alice, "alice_demo", "AliceDemo!2026")
        code_1 = alice.post("/api/inspection/code", json={}).json()["code"]
        code_2 = alice.post("/api/inspection/code", json={}).json()["code"]

        login(bob, "bob_demo", "BobDemo!2026")
        # Attempt 1: record actual single-mismatch assessment (no forced LOCKDOWN).
        resp_1 = bob.post("/api/inspection/verify", json={"code": code_1})
        assert resp_1.status_code == 403, resp_1.text
        body_1 = resp_1.json()
        assert body_1["outcome"] == "mismatch"
        a1 = body_1["jepa_assessment"]
        assert a1["status"] == "scored"
        assert a1["jepa_prediction_loss"] is not None
        assert a1["jepa_anomaly_score"] is not None
        assert a1["effective_threat_score"] is not None
        assert a1["effective_assurance_score"] is not None

        # If first mismatch didn't cross the calibrated policy threshold, attempt 2 tests repeated mismatch naturally.
        if not body_1["session_revoked"]:
            resp_2 = bob.post("/api/inspection/verify", json={"code": code_2})
            assert resp_2.status_code == 403, resp_2.text
            final_body = resp_2.json()
        else:
            final_body = body_1

        a_final = final_body["jepa_assessment"]
        assert a_final["jepa_anomaly_score"] >= 0.99
        assert a_final["effective_threat_score"] >= 0.95
        assert a_final["governance_state"] == "LOCKDOWN"
        assert final_body["account_security_state"] == "LOCKDOWN"
        assert final_body["session_revoked"] is True

        # Bob's session is revoked and re-login is blocked while in LOCKDOWN; Alice stays NOMINAL.
        assert bob.get("/api/account").status_code == 401
        bob_relogin = bob.post("/api/login", json={"username": "bob_demo", "password": "BobDemo!2026"})
        assert bob_relogin.status_code == 423
        assert alice.get("/api/account").status_code == 200
        assert _db_account_state(app.state.db_path, "alice_demo") == "NOMINAL"
        assert _db_account_state(app.state.db_path, "bob_demo") == "LOCKDOWN"

        # Verify audit records contain exact event ID, assessment ID, model identity, and reason.
        conn = sqlite3.connect(app.state.db_path)
        conn.row_factory = sqlite3.Row
        try:
            transition = conn.execute(
                "SELECT * FROM security_state_audit WHERE new_state='LOCKDOWN' ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            assert transition is not None
            t_meta = json.loads(transition["metadata"])
            assert t_meta["trigger_event_id"] == final_body["event_id"]
            assert t_meta["assessment_id"] == a_final["id"]
            assert t_meta["model_identity"]["app_jepa_checkpoint"]
            assert t_meta["model_identity"]["app_jepa_checkpoint_sha256"]
            assert t_meta["model_identity"]["graph_checkpoint_sha256"] == orig_ckpt_hash
            assert t_meta["reason"]
            assert t_meta["test_mode"] is False
        finally:
            conn.close()

        # Verify monitoring dashboard exposes events, four distinct metrics, decision, and reason.
        login(operator, "monitor_demo", "MonitorDemo!2026")
        mon = operator.get("/api/monitoring")
        assert mon.status_code == 200
        mon_data = mon.json()
        assert any(e["event_type"] == "inspection_code_mismatch" for e in mon_data["recent_events"])
        bob_assess = next(
            row for row in mon_data["latest_assessments"]
            if row["username"] == "bob_demo" and row["governance_state"] == "LOCKDOWN"
        )
        assert bob_assess["jepa_prediction_loss"] is not None
        assert bob_assess["jepa_anomaly_score"] is not None
        assert bob_assess["effective_threat_score"] >= 0.95
        assert bob_assess["effective_assurance_score"] is not None
        assert bob_assess["decision_allowed"] is False

    # Original checkpoint & heads remain completely untouched.
    assert hashlib.sha256(ORIG_CKPT.read_bytes()).hexdigest() == orig_ckpt_hash
    assert hashlib.sha256(ORIG_HEADS.read_bytes()).hexdigest() == orig_heads_hash


def test_operator_cannot_issue_or_verify_inspection_codes(tmp_path):
    app = create_app(tmp_path / "op-deny.sqlite3", jepa_service=ModelUnavailableTestService())
    with TestClient(app) as operator:
        login(operator, "monitor_demo", "MonitorDemo!2026")
        assert operator.post("/api/inspection/code", json={}).status_code == 403
        assert operator.get("/api/inspection/codes").status_code == 403
        assert operator.post("/api/inspection/verify", json={"code": "INSP-1234-5678"}).status_code == 403


def test_deterministic_high_anomaly_single_mismatch_triggers_ro_tdm_lockdown(tmp_path):
    app = create_app(
        tmp_path / "high-anomaly-single.sqlite3",
        jepa_service=ActualJEPAInferenceService(PROJECT_ROOT),
        live_jepa_service=DeterministicAppJEPADouble(anomaly_score=0.995, prediction_loss=0.0112),
    )
    with TestClient(app) as alice, TestClient(app) as bob:
        login(alice, "alice_demo", "AliceDemo!2026")
        alice_code = alice.post("/api/inspection/code", json={}).json()["code"]

        login(bob, "bob_demo", "BobDemo!2026")
        resp = bob.post("/api/inspection/verify", json={"code": alice_code})
        assert resp.status_code == 403
        body = resp.json()
        assert body["outcome"] == "mismatch"
        assert body["account_security_state"] == "LOCKDOWN"
        assert body["session_revoked"] is True
        a = body["jepa_assessment"]
        assert a["jepa_prediction_loss"] == 0.0112
        assert a["jepa_anomaly_score"] == 0.995
        assert a["effective_threat_score"] == 0.995
        assert a["effective_assurance_score"] is not None
        assert a["governance_state"] == "LOCKDOWN"
        assert _db_account_state(app.state.db_path, "bob_demo") == "LOCKDOWN"
        assert _db_account_state(app.state.db_path, "alice_demo") == "NOMINAL"


def test_inspection_fails_safe_when_model_unavailable(tmp_path):
    app = create_app(tmp_path / "no-model-insp.sqlite3", jepa_service=ModelUnavailableTestService())
    with TestClient(app) as alice, TestClient(app) as bob:
        login(alice, "alice_demo", "AliceDemo!2026")
        code = alice.post("/api/inspection/code", json={}).json()["code"]
        login(bob, "bob_demo", "BobDemo!2026")
        resp = bob.post("/api/inspection/verify", json={"code": code})
        assert resp.status_code == 403
        body = resp.json()
        assert body["outcome"] == "mismatch"
        assert body["jepa_assessment"]["status"] == "model_unavailable"
        assert body["account_security_state"] == "NOMINAL"
        assert body["session_revoked"] is False

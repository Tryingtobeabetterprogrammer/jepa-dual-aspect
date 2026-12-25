import json
import importlib.util
import sqlite3
import sys
import zipfile
from pathlib import Path

from app.jepa_adapter import map_events_to_behavior_rows
from app.jepa_inference import ActualJEPAInferenceService
from app.main import create_app
from conftest import ModelUnavailableTestService
from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_event_mapping_uses_existing_relation_and_neutral_unavailable_fields():
    account = "alice-id"
    rows, diagnostics = map_events_to_behavior_rows([
        {
            "id": "evt-1", "timestamp": "2026-12-02T10:30:00+00:00",
            "user_id": account, "event_type": "credit_transfer",
            "source_account": account, "destination_account": "bob-id", "amount": 150,
            "metadata": json.dumps({"transaction_id": "tx-1"}),
        }
    ], account)
    assert len(rows) == 2  # source and destination accounts in one actual transfer event
    assert {(row["source_type"], row["relation"], row["target_type"]) for row in rows} == {
        ("Process", "CALLS_API", "System")
    }
    assert {row["target_id"] for row in rows} == {
        "securecredits:account:alice-id", "securecredits:account:bob-id"
    }
    assert all(row["permissions"] == "Write" for row in rows)
    assert all(row["payload_bytes"] == 0 and row["is_suspicious"] == 0 and row["risk_score"] == 0.0 for row in rows)
    assert "amount" not in diagnostics["feature_mapping"]
    assert "not bytes" in diagnostics["feature_mapping"]["payload_bytes"]
    assert diagnostics["feature_mapping"]["node_input_dim"] == 39


def test_unknown_account_login_failure_is_not_assigned_to_an_account():
    rows, diagnostics = map_events_to_behavior_rows([
        {"id": "evt-unknown", "timestamp": "2026-12-02T10:30:00+00:00",
         "user_id": None, "source_account": None, "destination_account": None,
         "event_type": "login_failure", "metadata": '{"username":"not-a-demo-user"}'},
    ], "alice-id")
    assert rows == []
    assert diagnostics["ignored_event_ids"] == ["evt-unknown"]


def test_relation_order_reproduces_bundle_metadata():
    relation_types = ActualJEPAInferenceService.derive_training_relation_metadata(PROJECT_ROOT)
    bundle = PROJECT_ROOT / "EVIDENCE/LIVE_DEMO/COLAB_RESULTS/DualAspectJEPA_Inference_Bundle.zip"
    with zipfile.ZipFile(bundle) as archive:
        included = json.loads(archive.read("edge_types.json"))
    assert relation_types == [tuple(edge) for edge in included["edge_types"]]
    assert len(relation_types) == 26


def test_actual_service_returns_no_score_without_model_runtime():
    if not sys.platform.startswith("win"):
        return
    import pytest
    required = ("torch", "torch_geometric", "pandas", "networkx", "numpy")
    if all(importlib.util.find_spec(name) is not None for name in required):
        pytest.skip("Model runtime is present; unit tests do not execute the trained model")
    service = ActualJEPAInferenceService(PROJECT_ROOT)
    event = {"id": "safe-probe", "timestamp": "2026-12-02T10:00:00+00:00",
             "user_id": "demo-id", "source_account": "demo-id", "destination_account": None,
             "event_type": "login_success", "metadata": "{}"}
    result = service.score_account("demo-id", [event])
    assert result["status"] == "model_unavailable"
    assert "Missing model runtime packages" in result["reason"]
    assert "threat_score" not in result


def _login(client, username="alice_demo", password="AliceDemo!2026"):
    response = client.post("/api/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    client.headers.update({"X-CSRF-Token": response.json()["csrf_token"]})


def test_model_unavailable_keeps_no_score_and_does_not_block_normal_transfer(tmp_path):
    app = create_app(tmp_path / "no-model.sqlite3", jepa_service=ModelUnavailableTestService())
    with TestClient(app) as client:
        _login(client)
        assessment = client.get("/api/account").json()["jepa_assessment"]
        assert assessment["status"] == "model_unavailable"
        assert assessment["threat_score"] is None
        assert assessment["decision_allowed"] is None
        transfer = client.post("/api/transfers", json={"destination_username": "bob_demo", "amount": 8})
        assert transfer.status_code == 200, transfer.text
        assert transfer.json()["transfer_permitted"] is True
        assert transfer.json()["jepa_assessment"]["status"] == "model_unavailable"
        assert transfer.json()["jepa_assessment"]["threat_score"] is None
        assert client.get("/api/account").json()["security_state"] == "NOMINAL"


def test_repeated_failed_logins_are_collected_without_fabricated_detection(tmp_path):
    app = create_app(tmp_path / "failed-logins.sqlite3", jepa_service=ModelUnavailableTestService())
    with TestClient(app) as client:
        for _ in range(4):
            response = client.post("/api/login", json={"username": "alice_demo", "password": "wrong"})
            assert response.status_code == 401
        conn = sqlite3.connect(app.state.db_path)
        try:
            attempts = conn.execute("SELECT COUNT(*) FROM events WHERE event_type='login_failure'").fetchone()[0]
            state = conn.execute("SELECT a.security_state FROM accounts a JOIN users u ON u.id=a.user_id WHERE u.username='alice_demo'").fetchone()[0]
            result = conn.execute("SELECT status,threat_score,decision_allowed FROM jepa_assessments WHERE account_user_id=(SELECT id FROM users WHERE username='alice_demo') ORDER BY timestamp DESC,rowid DESC LIMIT 1").fetchone()
        finally:
            conn.close()
        assert attempts == 4
        assert state == "NOMINAL"
        assert result == ("model_unavailable", None, None)


def test_lockdown_blocks_direct_transfer_endpoint_even_with_valid_session(client):
    _login(client)
    conn = sqlite3.connect(client.app.state.db_path)
    try:
        user_id = conn.execute("SELECT id FROM users WHERE username='alice_demo'").fetchone()[0]
        conn.execute("UPDATE accounts SET security_state='LOCKDOWN' WHERE user_id=?", (user_id,))
        conn.commit()
    finally:
        conn.close()
    response = client.post("/api/transfers", json={"destination_username": "bob_demo", "amount": 25})
    assert response.status_code == 423
    assert "LOCKDOWN" in response.json()["detail"]
    conn = sqlite3.connect(client.app.state.db_path)
    try:
        balance = conn.execute("SELECT balance FROM accounts WHERE user_id=?", (user_id,)).fetchone()[0]
        tx_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        failure = conn.execute("SELECT COUNT(*) FROM events WHERE event_type='transfer_failure'").fetchone()[0]
    finally:
        conn.close()
    assert balance == 1000
    assert tx_count == 0
    assert failure == 1


def test_test_mode_lockdown_revokes_sessions_and_nominal_recovery_requires_fresh_login(client):
    _login(client)
    alice = client
    operator = type(client)(client.app)
    _login(operator, "monitor_demo", "MonitorDemo!2026")
    lock = operator.post("/api/monitoring/security-state", json={
        "username": "alice_demo", "state": "LOCKDOWN", "reason": "TEST MODE enforcement verification",
    })
    assert lock.status_code == 200
    assert alice.get("/api/account").status_code == 401
    nominal = operator.post("/api/monitoring/security-state", json={
        "username": "alice_demo", "state": "NOMINAL", "reason": "TEST MODE recovery verification",
    })
    assert nominal.status_code == 200
    assert alice.get("/api/account").status_code == 401  # old revoked session is never restored
    fresh = type(client)(client.app)
    _login(fresh)
    assert fresh.get("/api/account").status_code == 200


def test_admin_recovery_requires_operator_and_lockdown_and_keeps_old_session_revoked(client):
    alice = client
    anonymous = alice.post("/api/monitoring/recover", json={
        "username": "alice_demo", "reason": "review and approve recovery",
    })
    assert anonymous.status_code == 401
    _login(alice)
    operator = type(client)(client.app)
    operator_login = operator.post("/api/login", json={
        "username": "monitor_demo", "password": "MonitorDemo!2026",
    })
    assert operator_login.status_code == 200
    operator_auth = operator_login.json()
    operator.headers.update({"X-CSRF-Token": operator_auth["csrf_token"]})

    # The route rejects missing/invalid CSRF before reaching recovery logic.
    csrf = operator_auth["csrf_token"]
    operator.headers["X-CSRF-Token"] = "invalid-csrf-token"
    csrf_denied = operator.post("/api/monitoring/recover", json={
        "username": "alice_demo", "reason": "review and approve recovery",
    })
    assert csrf_denied.status_code == 403
    operator.headers["X-CSRF-Token"] = csrf

    forbidden = alice.post("/api/monitoring/recover", json={
        "username": "alice_demo", "reason": "review and approve recovery",
    })
    assert forbidden.status_code == 403
    not_locked = operator.post("/api/monitoring/recover", json={
        "username": "alice_demo", "reason": "review and approve recovery",
    })
    assert not_locked.status_code == 409

    degraded = operator.post("/api/monitoring/security-state", json={
        "username": "alice_demo", "state": "DEGRADED", "reason": "TEST MODE eligibility control",
    })
    assert degraded.status_code == 200
    degraded_recovery = operator.post("/api/monitoring/recover", json={
        "username": "alice_demo", "reason": "review and approve recovery",
    })
    assert degraded_recovery.status_code == 409
    assert "only to accounts in LOCKDOWN" in degraded_recovery.json()["detail"]

    seeded_lock = operator.post("/api/monitoring/security-state", json={
        "username": "alice_demo", "state": "LOCKDOWN", "reason": "TEST MODE recovery-route fixture",
    })
    assert seeded_lock.status_code == 200
    assert alice.get("/api/account").status_code == 401

    approved = operator.post("/api/monitoring/recover", json={
        "username": "alice_demo", "reason": "Administrator reviewed the isolated test fixture",
    })
    assert approved.status_code == 200, approved.text
    assert approved.json()["existing_sessions_restored"] is False
    assert alice.get("/api/account").status_code == 401

    fresh = type(client)(client.app)
    _login(fresh)
    assert fresh.get("/api/account").status_code == 200
    conn = sqlite3.connect(client.app.state.db_path)
    try:
        action = conn.execute(
            "SELECT id,timestamp,actor_user_id,target_user_id,metadata FROM security_actions "
            "WHERE action_type='administrator_recovery_approval' ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
        state = conn.execute(
            "SELECT a.security_state FROM accounts a JOIN users u ON u.id=a.user_id WHERE u.username='alice_demo'"
        ).fetchone()[0]
        operator_id = conn.execute("SELECT id FROM users WHERE username='monitor_demo'").fetchone()[0]
        alice_id = conn.execute("SELECT id FROM users WHERE username='alice_demo'").fetchone()[0]
        state_audit = conn.execute(
            "SELECT timestamp,actor_user_id,account_user_id,previous_state,new_state,metadata "
            "FROM security_state_audit WHERE account_user_id=? AND new_state='NOMINAL' "
            "ORDER BY timestamp DESC LIMIT 1", (alice_id,),
        ).fetchone()
        recovery_event = conn.execute(
            "SELECT user_id,source_account,metadata FROM events WHERE event_type='security_state_change' "
            "AND source_account=? ORDER BY rowid DESC LIMIT 1", (alice_id,),
        ).fetchone()
        unauthorized = conn.execute(
            "SELECT COUNT(*) FROM events WHERE event_type='unauthorized_access_attempt' "
            "AND json_extract(metadata,'$.path')='/api/monitoring/recover'"
        ).fetchone()[0]
        assert state == "NOMINAL"
        metadata = json.loads(action[4])
        assert action[2] == operator_id
        assert action[3] == alice_id
        assert action[1]
        assert metadata["admin_approved"] is True
        assert metadata["test_mode"] is False
        assert metadata["existing_sessions_restored"] is False
        assert state_audit[0] == action[1]
        assert state_audit[1] == operator_id
        assert state_audit[2] == alice_id
        assert state_audit[3] == "LOCKDOWN"
        assert state_audit[4] == "NOMINAL"
        assert json.loads(state_audit[5])["admin_approved"] is True
        assert recovery_event[0] == operator_id
        assert recovery_event[1] == alice_id
        assert json.loads(recovery_event[2])["to"] == "NOMINAL"
        assert unauthorized >= 3  # anonymous, non-operator, and CSRF-denied attempts
    finally:
        conn.close()


def test_scored_reassessment_does_not_silently_recover_lockdown(tmp_path):
    class LowRiskFixture:
        """TEST FIXTURE: policy-state test only; these values are not JEPA output."""
        def score_account(self, account_user_id, events):
            return {"status": "scored", "threat_score": 0.1, "assurance_score": 0.95,
                    "checkpoint_sha256": "TEST FIXTURE", "test_fixture": True}
        def runtime_status(self):
            return {"configured": True, "dependencies_present": True, "inference_loaded": True,
                    "test_fixture": True}

    app = create_app(tmp_path / "sticky-lockdown.sqlite3", jepa_service=LowRiskFixture())
    with TestClient(app) as operator:
        _login(operator, "monitor_demo", "MonitorDemo!2026")
        conn = sqlite3.connect(app.state.db_path)
        try:
            user_id = conn.execute("SELECT id FROM users WHERE username='alice_demo'").fetchone()[0]
            conn.execute("UPDATE accounts SET security_state='LOCKDOWN' WHERE user_id=?", (user_id,))
            conn.commit()
        finally:
            conn.close()
        result = operator.post("/api/monitoring/assess", json={"username": "alice_demo"})
        assert result.status_code == 200, result.text
        assessment = result.json()["assessment"]
        assert assessment["status"] == "scored"
        assert assessment["governance_state"] == "LOCKDOWN"
        assert assessment["decision_allowed"] is False
        assert "administrator-approved recovery" in assessment["reason"]

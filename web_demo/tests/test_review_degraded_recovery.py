"""Tests for the port-8001-only DEGRADED administrator restore route."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from app.main import RecoveryBody, create_app
from app import database
from conftest import ModelUnavailableTestService

ROOT = Path(__file__).resolve().parents[2]
REVIEW_DIR = ROOT / "EVIDENCE" / "LIVE_DEMO" / "BRUTE_FORCE_RO_TDM_20261202_183700"
sys.path.insert(0, str(REVIEW_DIR))
from review_recovery import install_degraded_restore_route


def make_review_app(db_path):
    app = create_app(db_path, jepa_service=ModelUnavailableTestService())
    monitor_route = next(r for r in app.routes if isinstance(r, APIRoute) and r.path == "/api/monitoring")
    recover_route = next(r for r in app.routes if isinstance(r, APIRoute) and r.path == "/api/monitoring/recover")
    operator_dependency = monitor_route.dependant.dependencies[0].call
    csrf_dependency = recover_route.dependant.dependencies[0].call
    install_degraded_restore_route(
        app, db_path, database, RecoveryBody, csrf_dependency, operator_dependency
    )
    return app


def login(client, username, password):
    response = client.post("/api/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    client.headers["X-CSRF-Token"] = response.json()["csrf_token"]
    return response.json()


def state(db_path, username):
    with database.connect(db_path) as conn:
        return conn.execute(
            "SELECT a.security_state FROM accounts a JOIN users u ON u.id=a.user_id WHERE u.username=?",
            (username,),
        ).fetchone()[0]


def test_degraded_restore_auth_csrf_audit_revocation_and_no_assessment(tmp_path):
    db_path = tmp_path / "degraded-restore.sqlite3"
    app = make_review_app(db_path)
    with TestClient(app) as anonymous:
        denied = anonymous.post("/api/review/restore-degraded", json={
            "username": "alice_demo", "reason": "administrator reviewed recovery",
        })
        assert denied.status_code == 401

    with TestClient(app) as alice, TestClient(app) as operator:
        login(alice, "alice_demo", "AliceDemo!2026")
        operator_login = login(operator, "monitor_demo", "MonitorDemo!2026")
        operator_id = None
        with database.connect(db_path) as conn:
            operator_id = conn.execute("SELECT id FROM users WHERE username='monitor_demo'").fetchone()[0]
            alice_id = conn.execute("SELECT id FROM users WHERE username='alice_demo'").fetchone()[0]

        # Missing CSRF and a non-operator session are both rejected and audited.
        saved_csrf = operator_login["csrf_token"]
        operator.headers.pop("X-CSRF-Token")
        no_csrf = operator.post("/api/review/restore-degraded", json={
            "username": "alice_demo", "reason": "administrator reviewed recovery",
        })
        assert no_csrf.status_code == 403
        operator.headers["X-CSRF-Token"] = saved_csrf
        non_operator = alice.post("/api/review/restore-degraded", json={
            "username": "alice_demo", "reason": "administrator reviewed recovery",
        })
        assert non_operator.status_code == 403

        locked_to_degraded = operator.post("/api/monitoring/security-state", json={
            "username": "alice_demo", "state": "DEGRADED", "reason": "TEST MODE recovery-route fixture",
        })
        assert locked_to_degraded.status_code == 200
        assert state(db_path, "alice_demo") == "DEGRADED"
        with database.connect(db_path) as conn:
            before_assessments = conn.execute(
                "SELECT COUNT(*) FROM jepa_assessments WHERE account_user_id=?", (alice_id,)
            ).fetchone()[0]

        restored = operator.post("/api/review/restore-degraded", json={
            "username": "alice_demo", "reason": "Administrator reviewed Alice DEGRADED state",
        })
        assert restored.status_code == 200, restored.text
        body = restored.json()
        assert body["admin_approved"] is True
        assert body["previous_state"] == "DEGRADED"
        assert body["security_state"] == "NOMINAL"
        assert body["existing_sessions_restored"] is False
        assert body["model_assessment_created"] is False
        assert body["revoked_session_count"] >= 1
        assert state(db_path, "alice_demo") == "NOMINAL"
        assert alice.get("/api/account").status_code == 401

        with database.connect(db_path) as conn:
            action = conn.execute(
                "SELECT timestamp,actor_user_id,target_user_id,metadata FROM security_actions "
                "WHERE action_type='administrator_degraded_recovery' ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            transition = conn.execute(
                "SELECT timestamp,actor_user_id,account_user_id,previous_state,new_state,metadata "
                "FROM security_state_audit WHERE account_user_id=? AND new_state='NOMINAL' "
                "ORDER BY rowid DESC LIMIT 1", (alice_id,),
            ).fetchone()
            recovery_event = conn.execute(
                "SELECT user_id,source_account,metadata FROM events WHERE event_type='security_state_change' "
                "AND source_account=? ORDER BY rowid DESC LIMIT 1", (alice_id,),
            ).fetchone()
            after_assessments = conn.execute(
                "SELECT COUNT(*) FROM jepa_assessments WHERE account_user_id=?", (alice_id,)
            ).fetchone()[0]
            unauthorized_count = conn.execute(
                "SELECT COUNT(*) FROM events WHERE event_type='unauthorized_access_attempt' "
                "AND json_extract(metadata,'$.path')='/api/review/restore-degraded'"
            ).fetchone()[0]
            role_denied_count = conn.execute(
                "SELECT COUNT(*) FROM events WHERE event_type='unauthorized_access_attempt' "
                "AND json_extract(metadata,'$.reason')='operator_role_required'"
            ).fetchone()[0]

        action_metadata = json.loads(action[3])
        assert action[0] and action[1] == operator_id and action[2] == alice_id
        assert action_metadata["admin_approved"] is True
        assert action_metadata["result"] == "approved"
        assert action_metadata["source"] == "administrator_degraded_recovery"
        assert action_metadata["revoked_session_count"] == body["revoked_session_count"]
        assert action_metadata["model_assessment_created"] is False
        assert transition[0] == action[0]
        assert transition[1:5] == (operator_id, alice_id, "DEGRADED", "NOMINAL")
        assert json.loads(transition[5])["admin_approved"] is True
        assert recovery_event[0:2] == (operator_id, alice_id)
        assert json.loads(recovery_event[2])["to"] == "NOMINAL"
        assert after_assessments == before_assessments
        assert unauthorized_count >= 2
        assert role_denied_count >= 1


def test_new_degraded_restore_cannot_reset_lockdown_and_old_policy_still_works(tmp_path):
    db_path = tmp_path / "lockdown-policy.sqlite3"
    app = make_review_app(db_path)
    with TestClient(app) as alice, TestClient(app) as operator:
        login(alice, "alice_demo", "AliceDemo!2026")
        login(operator, "monitor_demo", "MonitorDemo!2026")
        locked = operator.post("/api/monitoring/security-state", json={
            "username": "alice_demo", "state": "LOCKDOWN", "reason": "TEST MODE policy-preservation fixture",
        })
        assert locked.status_code == 200
        assert state(db_path, "alice_demo") == "LOCKDOWN"

        wrong_path = operator.post("/api/review/restore-degraded", json={
            "username": "alice_demo", "reason": "attempt degraded-only route against lockdown",
        })
        assert wrong_path.status_code == 409
        assert state(db_path, "alice_demo") == "LOCKDOWN"
        with database.connect(db_path) as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM security_actions WHERE action_type='administrator_degraded_recovery'"
            ).fetchone()[0] == 0
            rejected = conn.execute(
                "SELECT actor_user_id,target_user_id,metadata FROM security_actions "
                "WHERE action_type='administrator_degraded_recovery_rejected' ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            assert rejected[0] == conn.execute("SELECT id FROM users WHERE username='monitor_demo'").fetchone()[0]
            assert rejected[1] == conn.execute("SELECT id FROM users WHERE username='alice_demo'").fetchone()[0]
            rejected_metadata = json.loads(rejected[2])
            assert rejected_metadata["result"] == "rejected"
            assert rejected_metadata["requested_account_state"] == "LOCKDOWN"

        # The pre-existing endpoint remains the sole LOCKDOWN recovery path.
        existing_recovery = operator.post("/api/monitoring/recover", json={
            "username": "alice_demo", "reason": "Administrator reviewed LOCKDOWN recovery",
        })
        assert existing_recovery.status_code == 200, existing_recovery.text
        assert existing_recovery.json()["admin_approved"] is True
        assert state(db_path, "alice_demo") == "NOMINAL"
        assert alice.get("/api/account").status_code == 401
        with database.connect(db_path) as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM security_actions WHERE action_type='administrator_recovery_approval'"
            ).fetchone()[0] == 1

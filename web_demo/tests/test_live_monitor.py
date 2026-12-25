from __future__ import annotations

import json
import sqlite3

from fastapi.testclient import TestClient
from fastapi.routing import APIRoute

from app.database import add_event, connect, init_db, utc_now
from app.live_monitor import install_live_activity_endpoint
from app.main import create_app
from conftest import ModelUnavailableTestService


def sign_in(client, username, password):
    response = client.post("/api/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    client.headers["X-CSRF-Token"] = response.json()["csrf_token"]


def seed_live_transaction(db_path):
    with connect(db_path) as conn:
        users = {row["username"]: row["id"] for row in conn.execute("SELECT id,username FROM users")}
        conn.execute("UPDATE accounts SET balance=0 WHERE user_id=?", (users["bob_demo"],))
        conn.execute("UPDATE accounts SET balance=2000 WHERE user_id=?", (users["alice_demo"],))
        for tx_id, source, destination, amount, created_at in (
            ("tx-10", "alice_demo", "bob_demo", 10, "2026-12-01T14:41:32+00:00"),
            ("tx-990", "alice_demo", "bob_demo", 990, "2026-12-02T14:57:28+00:00"),
            ("tx-1", "bob_demo", "alice_demo", 1, "2026-12-02T15:55:09+00:00"),
            ("tx-live", "bob_demo", "alice_demo", 1999, "2026-12-02T15:55:23+00:00"),
        ):
            conn.execute("INSERT INTO transactions(id,source_account,destination_account,amount,created_at) VALUES(?,?,?,?,?)",
                         (tx_id, users[source], users[destination], amount, created_at))
        event_id = add_event(conn, "credit_transfer", user_id=users["bob_demo"],
                             source_account=users["bob_demo"], destination_account=users["alice_demo"],
                             amount=1999, metadata={"transaction_id": "tx-live", "destination_username": "alice_demo"})
        conn.execute("INSERT INTO jepa_assessments(id,timestamp,account_user_id,trigger_event_id,status,threat_score,assurance_score,governance_state,decision_allowed,reason,checkpoint_sha256,metadata) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                     ("assessment-live", utc_now(), users["bob_demo"], event_id, "model_unavailable", None, None, "NOMINAL", None,
                      "TEST FIXTURE: inference intentionally unavailable", None,
                      json.dumps({"details": {"test_fixture": True}})))


def make_monitor_app(review_path, live_path):
    app = create_app(review_path, jepa_service=ModelUnavailableTestService())
    monitor_route = next(route for route in app.routes if isinstance(route, APIRoute) and route.path == "/api/monitoring")
    operator_dependency = monitor_route.dependant.dependencies[0].call
    install_live_activity_endpoint(app, live_path, operator_dependency)
    return app


def test_live_activity_feed_is_operator_only_read_only_and_separate(tmp_path):
    review_path = tmp_path / "review.sqlite3"
    live_path = tmp_path / "live.sqlite3"
    init_db(live_path)
    seed_live_transaction(live_path)
    app = make_monitor_app(review_path, live_path)

    with TestClient(app) as guest:
        assert guest.get("/api/monitoring/live-application").status_code == 401
        sign_in(guest, "alice_demo", "AliceDemo!2026")
        assert guest.get("/api/monitoring/live-application").status_code == 403

    operator = TestClient(app)
    sign_in(operator, "monitor_demo", "MonitorDemo!2026")
    before = sqlite3.connect(live_path).execute("SELECT COUNT(*) FROM events").fetchone()[0]
    response = operator.get("/api/monitoring/live-application")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["separate_from_review_database"] is True
    assert data["source"] == "main_securecredits_database_read_only"
    assert data["transactions"][0]["amount"] == 1999
    assert data["transactions"][0]["full_balance_rule_match"] is True
    transfer = next(event for event in data["events"] if event["event_type"] == "credit_transfer")
    assert transfer["linked_assessment"]["status"] == "model_unavailable"
    assert transfer["linked_assessment"]["threat_score"] is None
    assert transfer["retrospective_rule_marker"] == "FULL_AVAILABLE_BALANCE_REVIEW"
    assert "not JEPA" in transfer["monitoring_outcome"]
    after = sqlite3.connect(live_path).execute("SELECT COUNT(*) FROM events").fetchone()[0]
    assert after == before

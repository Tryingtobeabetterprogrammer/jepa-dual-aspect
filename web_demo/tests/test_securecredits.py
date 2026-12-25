import json
import sqlite3


def login(client, username="alice_demo", password=None):
    password = password or {"alice_demo": "AliceDemo!2026", "bob_demo": "BobDemo!2026", "monitor_demo": "MonitorDemo!2026"}[username]
    response = client.post("/api/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    client.headers.update({"X-CSRF-Token": response.json()["csrf_token"]})
    return response.json()


def events(client, event_type=None):
    conn = sqlite3.connect(client.app.state.db_path)
    conn.row_factory = sqlite3.Row
    try:
        if event_type:
            rows = conn.execute("SELECT * FROM events WHERE event_type=? ORDER BY timestamp", (event_type,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM events ORDER BY timestamp").fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def test_login_and_passwords_are_hashed(client):
    result = login(client)
    assert result["user"]["username"] == "alice_demo"
    assert client.cookies.get("securecredits_session")
    conn = sqlite3.connect(client.app.state.db_path)
    rows = conn.execute("SELECT username,password_hash FROM users").fetchall()
    conn.close()
    credentials = {"alice_demo": "AliceDemo!2026", "bob_demo": "BobDemo!2026", "monitor_demo": "MonitorDemo!2026"}
    assert all("$" in hashed and credentials[username] not in hashed for username, hashed in rows)
    assert events(client, "login_success")


def test_invalid_credentials_are_logged(client):
    response = client.post("/api/login", json={"username": "alice_demo", "password": "incorrect"})
    assert response.status_code == 401
    logged = events(client, "login_failure")
    assert len(logged) == 1
    assert json.loads(logged[0]["metadata"])["username"] == "alice_demo"


def test_account_isolation_and_operator_authorization(client):
    login(client, "alice_demo")
    response = client.get("/api/account?username=bob_demo")
    assert response.status_code == 200
    assert response.json()["username"] == "alice_demo"
    assert "bob_demo" not in response.text
    assert client.get("/api/monitoring").status_code == 403
    unauthorized = events(client, "unauthorized_access_attempt")
    assert unauthorized and all(row["user_id"] for row in unauthorized)


def test_valid_transfer_updates_both_accounts_and_history(client):
    login(client, "alice_demo")
    transfer = client.post("/api/transfers", json={"destination_username": "bob_demo", "amount": 125})
    assert transfer.status_code == 200, transfer.text
    assert client.get("/api/account").json()["balance"] == 875
    assert len(client.get("/api/transactions").json()["transactions"]) == 1
    client.post("/api/logout")
    client.cookies.clear()
    login(client, "bob_demo")
    assert client.get("/api/account").json()["balance"] == 1125
    history = client.get("/api/transactions").json()["transactions"]
    assert history[0]["source_username"] == "alice_demo"
    assert history[0]["destination_username"] == "bob_demo"
    assert len(events(client, "credit_transfer")) == 1


def test_full_available_balance_is_held_by_explicit_policy_not_jepa(client):
    login(client)
    conn = sqlite3.connect(client.app.state.db_path)
    try:
        before_assessments = conn.execute("SELECT COUNT(*) FROM jepa_assessments").fetchone()[0]
    finally:
        conn.close()

    response = client.post("/api/transfers", json={"destination_username": "bob_demo", "amount": 1000})

    assert response.status_code == 202, response.text
    # Check immediately after the held transfer. The account/history reads below
    # are normal monitored requests and create their own JEPA assessments.
    conn = sqlite3.connect(client.app.state.db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM jepa_assessments").fetchone()[0] == before_assessments
    finally:
        conn.close()

    result = response.json()
    assert result["held"] is True
    assert result["status"] == "PENDING_REVIEW"
    assert result["hold_reason"] == "FULL_AVAILABLE_BALANCE_REVIEW"
    assert result["model_detected"] is False
    assert "No credits were moved" in result["message"]
    assert client.get("/api/account").json()["balance"] == 1000
    assert len(client.get("/api/transactions").json()["transactions"]) == 0
    pending = client.get("/api/transactions").json()["pending_reviews"]
    assert len(pending) == 1
    assert pending[0]["status"] == "PENDING_REVIEW"
    assert pending[0]["rule_code"] == "FULL_AVAILABLE_BALANCE_REVIEW"

    conn = sqlite3.connect(client.app.state.db_path)
    try:
        assert conn.execute("SELECT balance FROM accounts WHERE user_id=(SELECT id FROM users WHERE username='bob_demo')").fetchone()[0] == 1000
        assert conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM transaction_holds").fetchone()[0] == 1
        row = conn.execute("SELECT metadata FROM events WHERE event_type='transfer_held'").fetchone()
        metadata = json.loads(row[0])
        assert metadata["source"] == "server_side_transaction_policy"
        assert metadata["model_detected"] is False
        assert metadata["result"] == "PENDING_REVIEW"
        assert conn.execute("SELECT COUNT(*) FROM events WHERE event_type='credit_transfer'").fetchone()[0] == 0
    finally:
        conn.close()


def test_insufficient_balance_is_rejected_and_logged(client):
    login(client)
    response = client.post("/api/transfers", json={"destination_username": "bob_demo", "amount": 1001})
    assert response.status_code == 400
    assert client.get("/api/account").json()["balance"] == 1000
    assert json.loads(events(client, "transfer_failure")[0]["metadata"])["reason"] == "Insufficient balance"


def test_negative_transfer_is_rejected_and_logged(client):
    login(client)
    response = client.post("/api/transfers", json={"destination_username": "bob_demo", "amount": -5})
    assert response.status_code == 400
    assert client.get("/api/account").json()["balance"] == 1000
    assert json.loads(events(client, "transfer_failure")[0]["metadata"])["reason"] == "Transfer amount must be a positive integer"


def test_session_revocation_blocks_existing_session(client):
    login(client, "alice_demo")
    alice_client = client
    operator = type(client)(client.app)
    login(operator, "monitor_demo", "MonitorDemo!2026")
    response = operator.post("/api/monitoring/revoke-sessions", json={"username": "alice_demo"})
    assert response.status_code == 200
    assert response.json()["revoked_sessions"] == 1
    assert alice_client.get("/api/account").status_code == 401
    assert events(operator, "session_revocation")


def test_unauthorized_requests_are_logged(client):
    response = client.post("/api/transfers", json={"destination_username": "bob_demo", "amount": 1})
    assert response.status_code == 401
    logged = events(client, "unauthorized_access_attempt")
    assert len(logged) == 1
    metadata = json.loads(logged[0]["metadata"])
    assert metadata["path"] == "/api/transfers"


def test_activity_logging_and_security_state_audit(client):
    login(client)
    client.get("/api/account")
    client.post("/api/transfers", json={"destination_username": "bob_demo", "amount": 20})
    client.post("/api/logout")
    logged_types = {row["event_type"] for row in events(client)}
    assert {"login_success", "balance_view", "credit_transfer", "logout"} <= logged_types

    operator = type(client)(client.app)
    login(operator, "monitor_demo", "MonitorDemo!2026")
    change = operator.post("/api/monitoring/security-state", json={"username": "bob_demo", "state": "LOCKDOWN", "reason": "test audit"})
    assert change.status_code == 200
    monitor = operator.get("/api/monitoring").json()
    bob = next(a for a in monitor["accounts"] if a["username"] == "bob_demo")
    assert bob["security_state"] == "LOCKDOWN"
    assert monitor["security_state_changes"][0]["previous_state"] == "NOMINAL"
    assert monitor["security_state_changes"][0]["new_state"] == "LOCKDOWN"
    assert monitor["security_state_changes"][0]["metadata"]["jepa_inference"] is False

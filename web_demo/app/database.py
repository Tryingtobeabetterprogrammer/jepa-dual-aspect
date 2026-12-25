"""SQLite schema, connections, demo account seeding, and structured activity events."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .security import hash_password

SECURITY_STATES = ("NOMINAL", "ELEVATED", "DEGRADED", "ISLAND", "LOCKDOWN")
DEMO_USERS = {
    "alice_demo": ("AliceDemo!2026", False),
    "bob_demo": ("BobDemo!2026", False),
    # Operator access is separate so ordinary account users cannot view each other's data.
    "monitor_demo": ("MonitorDemo!2026", True),
}

# Set by the HTTP middleware for the duration of each request. The directly
# connected peer address is used; untrusted forwarded headers are ignored.
request_client_ip: ContextVar[str | None] = ContextVar("securecredits_client_ip", default=None)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=10, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def init_db(db_path: str | Path) -> None:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            is_operator INTEGER NOT NULL DEFAULT 0 CHECK (is_operator IN (0,1)),
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS accounts (
            user_id TEXT PRIMARY KEY REFERENCES users(id),
            balance INTEGER NOT NULL DEFAULT 1000 CHECK (balance >= 0),
            security_state TEXT NOT NULL DEFAULT 'NOMINAL'
                CHECK (security_state IN ('NOMINAL','ELEVATED','DEGRADED','ISLAND','LOCKDOWN'))
        );
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            token_hash TEXT NOT NULL UNIQUE,
            csrf_token TEXT NOT NULL,
            user_id TEXT NOT NULL REFERENCES users(id),
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            revoked_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_sessions_active ON sessions(user_id, revoked_at, expires_at);
        CREATE TABLE IF NOT EXISTS transactions (
            id TEXT PRIMARY KEY,
            source_account TEXT NOT NULL REFERENCES accounts(user_id),
            destination_account TEXT NOT NULL REFERENCES accounts(user_id),
            amount INTEGER NOT NULL CHECK (amount > 0),
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_transactions_accounts ON transactions(source_account, destination_account, created_at);
        CREATE TABLE IF NOT EXISTS transaction_holds (
            id TEXT PRIMARY KEY,
            source_account TEXT NOT NULL REFERENCES accounts(user_id),
            destination_account TEXT NOT NULL REFERENCES accounts(user_id),
            amount INTEGER NOT NULL CHECK (amount > 0),
            created_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'PENDING_REVIEW' CHECK (status IN ('PENDING_REVIEW','RELEASED','REJECTED')),
            rule_code TEXT NOT NULL,
            metadata TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_transaction_holds_accounts
            ON transaction_holds(source_account, destination_account, created_at);
        CREATE TABLE IF NOT EXISTS events (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            user_id TEXT REFERENCES users(id),
            event_type TEXT NOT NULL,
            source_account TEXT,
            destination_account TEXT,
            amount INTEGER,
            metadata TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp DESC);
        CREATE TABLE IF NOT EXISTS security_state_audit (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            actor_user_id TEXT NOT NULL REFERENCES users(id),
            account_user_id TEXT NOT NULL REFERENCES users(id),
            previous_state TEXT NOT NULL,
            new_state TEXT NOT NULL,
            metadata TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS security_actions (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            actor_user_id TEXT NOT NULL REFERENCES users(id),
            action_type TEXT NOT NULL,
            target_user_id TEXT REFERENCES users(id),
            metadata TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS jepa_assessments (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            account_user_id TEXT NOT NULL REFERENCES users(id),
            trigger_event_id TEXT,
            status TEXT NOT NULL CHECK (status IN ('scored','model_unavailable','invalid_input','uncertain','governance_uncertainty')),
            threat_score REAL,
            assurance_score REAL,
            governance_state TEXT NOT NULL CHECK (governance_state IN ('NOMINAL','ELEVATED','DEGRADED','ISLAND','LOCKDOWN')),
            decision_allowed INTEGER CHECK (decision_allowed IS NULL OR decision_allowed IN (0,1)),
            reason TEXT NOT NULL,
            checkpoint_sha256 TEXT,
            metadata TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_jepa_assessments_account_time
            ON jepa_assessments(account_user_id, timestamp DESC);
        CREATE TABLE IF NOT EXISTS inspection_codes (
            id TEXT PRIMARY KEY,
            owner_user_id TEXT NOT NULL REFERENCES users(id),
            code_hash TEXT NOT NULL UNIQUE,
            code_hint TEXT NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'ACTIVE'
                CHECK (status IN ('ACTIVE','USED','EXPIRED','COMPROMISED')),
            used_at TEXT,
            used_by_user_id TEXT REFERENCES users(id),
            metadata TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_inspection_codes_owner_created
            ON inspection_codes(owner_user_id, created_at DESC);
        """)
        for username, (password, is_operator) in DEMO_USERS.items():
            row = conn.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()
            if row:
                user_id = row["id"]
                # Upgrade old demo rows safely without replacing an existing password.
                conn.execute("UPDATE users SET is_operator=? WHERE id=?", (int(is_operator), user_id))
            else:
                user_id = str(uuid.uuid4())
                conn.execute(
                    "INSERT INTO users(id,username,password_hash,is_operator,created_at) VALUES(?,?,?,?,?)",
                    (user_id, username, hash_password(password), int(is_operator), utc_now()),
                )
            if not is_operator:
                conn.execute("INSERT OR IGNORE INTO accounts(user_id,balance,security_state) VALUES(?,1000,'NOMINAL')", (user_id,))


def add_event(
    conn: sqlite3.Connection,
    event_type: str,
    *,
    user_id: str | None = None,
    source_account: str | None = None,
    destination_account: str | None = None,
    amount: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    event_metadata = dict(metadata or {})
    client_ip = request_client_ip.get()
    if client_ip:
        event_metadata["client_ip"] = client_ip
    event_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO events(id,timestamp,user_id,event_type,source_account,destination_account,amount,metadata) VALUES(?,?,?,?,?,?,?,?)",
        (event_id, utc_now(), user_id, event_type, source_account, destination_account, amount,
         json.dumps(event_metadata, sort_keys=True)),
    )
    return event_id

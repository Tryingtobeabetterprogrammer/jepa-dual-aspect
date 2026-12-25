"""Authenticated, read-only view of the main SecureCredits database for TRM."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException


SEEDED_STARTING_CREDITS = 1000


def _full_balance_transactions(conn, account_rows) -> set[str]:
    """Identify ledger-reconciled whole-balance transfers; this is not model output."""
    balances = {row["id"]: int(row["balance"]) for row in account_rows}
    movements = {account_id: 0 for account_id in balances}
    transactions = conn.execute("""
        SELECT id,source_account,destination_account,amount,created_at
        FROM transactions ORDER BY created_at,id
    """).fetchall()
    for tx in transactions:
        movements[tx["source_account"]] -= int(tx["amount"])
        movements[tx["destination_account"]] += int(tx["amount"])
    opening = {account_id: balance - movements[account_id] for account_id, balance in balances.items()}
    if any(value != SEEDED_STARTING_CREDITS for value in opening.values()):
        return set()
    reconstructed = dict(opening)
    matches = set()
    for tx in transactions:
        before = reconstructed[tx["source_account"]]
        amount = int(tx["amount"])
        if before > 0 and amount == before:
            matches.add(tx["id"])
        reconstructed[tx["source_account"]] -= amount
        reconstructed[tx["destination_account"]] += amount
    return matches if reconstructed == balances else set()


def read_live_activity(db_path: str | Path) -> dict:
    """Read current app activity without writing to or initializing its database."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError("The main SecureCredits database does not exist yet.")
    uri = f"file:{path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {"users", "accounts", "events", "transactions", "jepa_assessments"}
        if not required.issubset(tables):
            raise sqlite3.OperationalError("Main app database schema is incomplete.")
        account_rows = conn.execute("""
            SELECT u.id,u.username,a.balance,a.security_state
            FROM accounts a JOIN users u ON u.id=a.user_id WHERE u.is_operator=0 ORDER BY u.username
        """).fetchall()
        full_balance_ids = _full_balance_transactions(conn, account_rows)

        assessment_rows = conn.execute("""
            SELECT a.id,a.timestamp,a.account_user_id,u.username,a.trigger_event_id,a.status,
                   a.threat_score,a.assurance_score,a.governance_state,a.decision_allowed,
                   a.reason,a.checkpoint_sha256,a.metadata
            FROM jepa_assessments a JOIN users u ON u.id=a.account_user_id
            ORDER BY a.timestamp DESC,a.rowid DESC LIMIT 40
        """).fetchall()
        assessments = []
        by_event = {}
        for row in assessment_rows:
            item = dict(row)
            item["metadata"] = json.loads(item["metadata"] or "{}")
            item["decision_allowed"] = None if item["decision_allowed"] is None else bool(item["decision_allowed"])
            assessments.append(item)
            if item["trigger_event_id"] and item["trigger_event_id"] not in by_event:
                by_event[item["trigger_event_id"]] = item

        event_rows = conn.execute("""
            SELECT e.*,u.username,src.username AS source_username,dst.username AS destination_username
            FROM events e LEFT JOIN users u ON u.id=e.user_id
            LEFT JOIN users src ON src.id=e.source_account
            LEFT JOIN users dst ON dst.id=e.destination_account
            ORDER BY e.timestamp DESC,e.rowid DESC LIMIT 60
        """).fetchall()
        events = []
        for row in event_rows:
            item = dict(row)
            item["metadata"] = json.loads(item["metadata"] or "{}")
            assessment = by_event.get(item["id"])
            item["linked_assessment"] = None
            if assessment:
                details = assessment["metadata"].get("details", {})
                item["linked_assessment"] = {
                    "status": assessment["status"],
                    "threat_score": assessment["threat_score"],
                    "assurance_score": assessment["assurance_score"],
                    "predicted_class": details.get("predicted_class"),
                    "jepa_prediction_loss": details.get("jepa_prediction_loss"),
                    "governance_state": assessment["governance_state"],
                    "decision_allowed": assessment["decision_allowed"],
                    "reason": assessment["reason"],
                }
            if item["event_type"] == "transfer_held":
                item["monitoring_outcome"] = "PENDING REVIEW — server transaction policy; not JEPA"
            elif item["event_type"] == "credit_transfer":
                transaction_id = item["metadata"].get("transaction_id")
                if transaction_id in full_balance_ids:
                    item["monitoring_outcome"] = "COMMITTED - retrospective full-balance rule match; not JEPA; no reversal"
                    item["retrospective_rule_marker"] = "FULL_AVAILABLE_BALANCE_REVIEW"
                elif assessment and assessment["status"] != "scored":
                    item["monitoring_outcome"] = f"Committed; linked assessment status {assessment['status']}; no score"
                else:
                    item["monitoring_outcome"] = (
                        "Committed; linked assessment recorded" if assessment
                        else "Committed; linked JEPA assessment is recorded"
                    )
            elif item["event_type"] == "transfer_failure":
                item["monitoring_outcome"] = f"Denied: {item['metadata'].get('reason', 'transfer failure')}"
            elif assessment:
                item["monitoring_outcome"] = f"Actual assessment: {assessment['status']}"
            else:
                item["monitoring_outcome"] = "Recorded event; no linked JEPA assessment"
            events.append(item)

        transactions = [dict(row) for row in conn.execute("""
            SELECT t.id,t.created_at,t.amount,src.username AS source_username,dst.username AS destination_username
            FROM transactions t JOIN users src ON src.id=t.source_account
            JOIN users dst ON dst.id=t.destination_account
            ORDER BY t.created_at DESC LIMIT 30
        """).fetchall()]
        for transaction in transactions:
            transaction["full_balance_rule_match"] = transaction["id"] in full_balance_ids
        holds = []
        if "transaction_holds" in tables:
            holds = [dict(row) for row in conn.execute("""
                SELECT h.id,h.created_at,h.amount,h.status,h.rule_code,
                       src.username AS source_username,dst.username AS destination_username
                FROM transaction_holds h JOIN users src ON src.id=h.source_account
                JOIN users dst ON dst.id=h.destination_account
                ORDER BY h.created_at DESC LIMIT 30
            """).fetchall()]
        accounts = [{key: row[key] for key in ("username", "balance", "security_state")} for row in account_rows]
        return {
            "source": "main_securecredits_database_read_only",
            "database_label": "Live SecureCredits application database (read-only)",
            "separate_from_review_database": True,
            "accounts": accounts,
            "events": events,
            "transactions": transactions,
            "pending_reviews": holds,
            "assessments": assessments,
        }
    finally:
        conn.close()


def install_live_activity_endpoint(app: FastAPI, db_path: str | Path, operator_dependency) -> None:
    """Install an operator-only read endpoint without merging the two databases."""
    app.state.live_activity_db_path = Path(db_path).resolve()

    @app.get("/api/monitoring/live-application")
    def live_application(_operator=Depends(operator_dependency)):
        try:
            return read_live_activity(app.state.live_activity_db_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (sqlite3.Error, ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=503, detail=f"Live application feed unavailable: {type(exc).__name__}") from exc

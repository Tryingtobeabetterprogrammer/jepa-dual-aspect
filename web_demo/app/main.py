"""SecureCredits: isolated FastAPI + SQLite Stage 1 research demo."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import sys
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, StrictInt, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.governance.control_plane import TrustDegradationModel, TrustState

from .database import DEMO_USERS, SECURITY_STATES, add_event, connect, init_db, request_client_ip, utc_now
from .jepa_inference import ActualJEPAInferenceService
from .live_jepa import ActualLiveJEPAService
from .remote_jepa import RemoteJEPAInferenceService
from .ro_tdm_integration import _threshold, assess_account
from .security import hash_password, new_csrf_token, new_session_token, token_digest, verify_password

APP_DIR = Path(__file__).resolve().parent
WEB_DIR = APP_DIR.parent
COOKIE_NAME = "securecredits_session"
SESSION_HOURS = 8


class LoginBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class TransferBody(BaseModel):
    destination_username: str = Field(min_length=1, max_length=64)
    amount: StrictInt


class StateBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    state: str
    reason: str = Field(default="Manual demo state change", max_length=240)


class RevokeBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)


class AssessmentBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)


class RecoveryBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    reason: str = Field(min_length=8, max_length=240)


class RegisterDemoBody(BaseModel):
    username: str = Field(min_length=3, max_length=40)
    password: str = Field(min_length=8, max_length=128)


class SimulateOutageBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    reason: str = Field(default="Simulated PDP outage (TEST MODE ISLAND check)", max_length=240)


class InspectionVerifyBody(BaseModel):
    code: str = Field(min_length=1, max_length=64)


TAMPERED_TRANSFER_KEYS = frozenset({
    "source_username",
    "from_username",
    "source_account",
    "balance",
    "balance_override",
    "credit_delta",
    "grant_credits",
    "grant_amount",
    "bypass_authorization",
    "bypass_auth",
    "admin_override",
    "force_credit",
    "server_authorized",
    "skip_balance_check",
    "role_override",
    "modify_balance",
})
TAMPERED_TRANSFER_ACTIONS = frozenset({"grant_credits", "override_balance", "claim_credits"})


def _inspection_ttl_seconds() -> int:
    raw = os.getenv("SECURECREDITS_INSPECTION_CODE_TTL_SECONDS", "120")
    try:
        ttl = int(raw)
    except ValueError as exc:
        raise ValueError("SECURECREDITS_INSPECTION_CODE_TTL_SECONDS must be an integer") from exc
    if ttl < 1 or ttl > 3600:
        raise ValueError("SECURECREDITS_INSPECTION_CODE_TTL_SECONDS must be between 1 and 3600")
    return ttl


def _enrich_assessment_fields(result: dict) -> dict:
    metadata = result.get("metadata") or {}
    details = metadata.get("details") or {}
    governance = details.get("governance") or {}
    result["jepa_prediction_loss"] = metadata.get(
        "jepa_prediction_loss", details.get("jepa_prediction_loss")
    )
    result["jepa_anomaly_score"] = metadata.get(
        "jepa_anomaly_score", details.get("jepa_anomaly_score")
    )
    result["effective_threat_score"] = metadata.get(
        "effective_threat_score", governance.get("effective_threat_score")
    )
    result["effective_assurance_score"] = metadata.get(
        "effective_assurance_score",
        governance.get("effective_assurance_score", result.get("assurance_score")),
    )
    result["model_identity"] = metadata.get(
        "model_identity", governance.get("model_identity")
    )
    return result


def create_app(
    db_path: str | Path | None = None,
    jepa_service=None,
    live_jepa_service=None,
) -> FastAPI:
    env_db_path = os.getenv("SECURECREDITS_DB_PATH")
    chosen_path = (
        Path(db_path) if db_path
        else (Path(env_db_path) if env_db_path else WEB_DIR / "database" / "securecredits.sqlite3")
    )
    init_db(chosen_path)
    app = FastAPI(title="SecureCredits", docs_url=None, redoc_url=None)
    app.state.db_path = chosen_path
    remote_url = os.getenv("SECURECREDITS_JEPA_SERVICE_URL")
    app.state.jepa_service = jepa_service if jepa_service is not None else (
        RemoteJEPAInferenceService() if remote_url else ActualJEPAInferenceService()
    )
    app.state.live_jepa_service = (
        live_jepa_service if live_jepa_service is not None
        else (ActualLiveJEPAService() if jepa_service is None else None)
    )
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    templates = Jinja2Templates(directory=WEB_DIR / "templates")

    @app.middleware("http")
    async def capture_client_ip(request: Request, call_next):
        peer = request.client.host if request.client else None
        token = request_client_ip.set(peer)
        try:
            return await call_next(request)
        finally:
            request_client_ip.reset(token)

    def db():
        return connect(app.state.db_path)

    def run_assessment(user_id: str | None, event_id: str | None = None):
        if not user_id:
            return None
        try:
            return assess_account(app, str(user_id), event_id)
        except Exception as exc:
            # Inference or monitoring failures must never fabricate a score or
            # prevent an otherwise permitted demo action.
            return {"status": "uncertain", "reason": f"Assessment persistence failed: {type(exc).__name__}: {exc}",
                    "threat_score": None, "decision_allowed": None}

    def latest_assessment(conn, user_id: str):
        row = conn.execute(
            "SELECT id,timestamp,status,threat_score,assurance_score,governance_state,decision_allowed,reason,checkpoint_sha256,metadata "
            "FROM jepa_assessments WHERE account_user_id=? ORDER BY timestamp DESC,rowid DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        if not row:
            return {"status": "not_run", "threat_score": None, "governance_state": None,
                    "decision_allowed": None, "reason": "No model assessment has run for this account."}
        result = dict(row)
        result["decision_allowed"] = None if result["decision_allowed"] is None else bool(result["decision_allowed"])
        result["metadata"] = json.loads(result["metadata"])
        return _enrich_assessment_fields(result)

    def audit_unauthorized(request: Request, user_id: str | None = None) -> None:
        with closing(db()) as conn:
            event_id = add_event(conn, "unauthorized_access_attempt", user_id=user_id,
                      metadata={"path": request.url.path, "method": request.method})
        if user_id:
            run_assessment(user_id, event_id)

    def current_session(request: Request):
        token = request.cookies.get(COOKIE_NAME)
        if not token:
            audit_unauthorized(request)
            raise HTTPException(status_code=401, detail="Authentication required")
        with closing(db()) as conn:
            row = conn.execute("""
                SELECT s.id AS session_id,s.csrf_token,s.user_id,s.expires_at,
                       u.username,u.is_operator
                FROM sessions s JOIN users u ON u.id=s.user_id
                WHERE s.token_hash=? AND s.revoked_at IS NULL
            """, (token_digest(token),)).fetchone()
        if not row or datetime.fromisoformat(row["expires_at"]) <= datetime.now(timezone.utc):
            audit_unauthorized(request, row["user_id"] if row else None)
            raise HTTPException(status_code=401, detail="Session is invalid or expired")
        return row

    def require_csrf(
        request: Request,
        session=Depends(current_session),
        x_csrf_token: Annotated[str | None, Header()] = None,
    ):
        if not x_csrf_token or not __import__("hmac").compare_digest(x_csrf_token, session["csrf_token"]):
            with closing(db()) as conn:
                event_id = add_event(conn, "unauthorized_access_attempt", user_id=session["user_id"],
                          metadata={"path": request.url.path, "method": request.method, "reason": "csrf_validation_failed"})
            if not session["is_operator"]:
                run_assessment(session["user_id"], event_id)
            raise HTTPException(status_code=403, detail="CSRF validation failed")
        return session

    def require_operator(session=Depends(current_session)):
        if not session["is_operator"]:
            with closing(db()) as conn:
                add_event(conn, "unauthorized_access_attempt", user_id=session["user_id"],
                          metadata={"reason": "operator_role_required"})
            raise HTTPException(status_code=403, detail="Operator access required")
        return session

    def log_authenticated_unauthorized(session, path: str) -> None:
        with closing(db()) as conn:
            event_id = add_event(conn, "unauthorized_access_attempt", user_id=session["user_id"],
                      metadata={"path": path, "reason": "authorization_denied"})
        if not session["is_operator"]:
            run_assessment(session["user_id"], event_id)

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        return templates.TemplateResponse(request=request, name="index.html", context={})

    @app.get("/health")
    def health():
        return {"status": "ok", "application": "SecureCredits", "jepa_integrated": True,
                "inference_execution": "not verified until an account event is scored",
                "jepa_runtime": app.state.jepa_service.runtime_status(),
                "app_jepa_runtime": (
                    app.state.live_jepa_service.runtime_status()
                    if getattr(app.state, "live_jepa_service", None) is not None else None
                )}

    def _account_posture(user_id: str, session_id: str | None = None) -> tuple[str, bool]:
        with closing(db()) as conn:
            account_row = conn.execute(
                "SELECT security_state FROM accounts WHERE user_id=?", (user_id,)
            ).fetchone()
            revoked = False
            if session_id:
                sess = conn.execute(
                    "SELECT revoked_at FROM sessions WHERE id=?", (session_id,)
                ).fetchone()
                revoked = bool(not sess or sess["revoked_at"] is not None)
        return (str(account_row["security_state"]) if account_row else "NOMINAL"), revoked

    def _reject_credit_modification(
        *,
        session,
        endpoint: str,
        raw_amount: Any,
        metadata: dict[str, Any],
        detail: str,
    ) -> JSONResponse:
        user_id = session["user_id"]
        safe_amount = raw_amount if isinstance(raw_amount, int) and not isinstance(raw_amount, bool) else None
        with closing(db()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            account_row = conn.execute(
                "SELECT balance, security_state FROM accounts WHERE user_id=?", (user_id,)
            ).fetchone()
            if account_row and account_row["security_state"] == "LOCKDOWN":
                conn.rollback()
                raise HTTPException(
                    status_code=423,
                    detail="Account is in LOCKDOWN; credit operations are blocked.",
                )
            event_id = add_event(
                conn,
                "unauthorized_credit_modification_attempt",
                user_id=user_id,
                source_account=user_id,
                amount=safe_amount,
                metadata={
                    "endpoint": endpoint,
                    "rejected": True,
                    "balance_modified": False,
                    **metadata,
                },
            )
            conn.commit()
        assessment = run_assessment(user_id, event_id)
        with closing(db()) as conn:
            post_row = conn.execute(
                "SELECT balance, security_state FROM accounts WHERE user_id=?", (user_id,)
            ).fetchone()
            sess = conn.execute(
                "SELECT revoked_at FROM sessions WHERE id=?", (session["session_id"],)
            ).fetchone()
        current_balance = int(post_row["balance"]) if post_row else 0
        security_state = str(post_row["security_state"]) if post_row else "NOMINAL"
        session_revoked = bool(not sess or sess["revoked_at"] is not None)
        return JSONResponse(
            status_code=403,
            content={
                "ok": False,
                "rejected": True,
                "balance_modified": False,
                "current_balance": current_balance,
                "detail": detail,
                "event_id": event_id,
                "event_type": "unauthorized_credit_modification_attempt",
                "account_security_state": security_state,
                "session_revoked": session_revoked,
                "jepa_assessment": assessment,
            },
        )

    @app.post("/api/credits/claim")
    def claim_credits(body: dict[str, Any] = Body(default_factory=dict), session=Depends(require_csrf)):
        if session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/credits/claim")
            raise HTTPException(status_code=403, detail="Operator accounts cannot claim credits")
        raw_amount = body.get("requested_credits", body.get("amount"))
        claim_type = str(body.get("claim_type") or "client_balance_override")[:64]
        return _reject_credit_modification(
            session=session,
            endpoint="/api/credits/claim",
            raw_amount=raw_amount,
            metadata={
                "claim_type": claim_type,
                "requested_credits": raw_amount if isinstance(raw_amount, (int, float, str)) else None,
                "target_balance": body.get("target_balance") if isinstance(body.get("target_balance"), (int, float, str)) else None,
                "client_payload_keys": sorted(str(k) for k in body.keys())[:20],
                "simulated_devtools_attack": bool(body.get("simulated_devtools_attack")),
                "reason": "Unauthorized client-side credit modification or claim rejected",
            },
            detail="Unauthorized credit modification rejected: client-supplied credit claims cannot alter account balance.",
        )

    @app.post("/api/inspection/code")
    def issue_inspection_code(session=Depends(require_csrf)):
        if session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/inspection/code")
            raise HTTPException(status_code=403, detail="Operator accounts do not hold inspection codes")
        ttl_seconds = _inspection_ttl_seconds()
        now_dt = datetime.now(timezone.utc)
        created_at = now_dt.isoformat(timespec="seconds")
        expires_at = (now_dt + timedelta(seconds=ttl_seconds)).isoformat(timespec="seconds")
        raw_code = f"INSP-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}"
        code_hash = hashlib.sha256(raw_code.encode("utf-8")).hexdigest()
        code_hint = f"INSP-****-{raw_code[-4:]}"
        code_id = str(uuid.uuid4())
        with closing(db()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            account = conn.execute(
                "SELECT security_state FROM accounts WHERE user_id=?", (session["user_id"],)
            ).fetchone()
            if account and account["security_state"] == "LOCKDOWN":
                conn.rollback()
                raise HTTPException(status_code=423, detail="Account is in LOCKDOWN; inspection code generation is blocked.")
            conn.execute(
                """INSERT INTO inspection_codes(
                    id,owner_user_id,code_hash,code_hint,created_at,expires_at,status,metadata
                ) VALUES(?,?,?,?,?,?,'ACTIVE',?)""",
                (code_id, session["user_id"], code_hash, code_hint, created_at, expires_at,
                 json.dumps({"simulated_code": True, "single_use": True, "ttl_seconds": ttl_seconds}, sort_keys=True)),
            )
            event_id = add_event(
                conn,
                "inspection_code_issued",
                user_id=session["user_id"],
                source_account=session["user_id"],
                metadata={
                    "code_id": code_id,
                    "code_hint": code_hint,
                    "expires_at": expires_at,
                    "single_use": True,
                    "simulated_code": True,
                },
            )
            conn.commit()
        assessment = run_assessment(session["user_id"], event_id)
        security_state, _ = _account_posture(session["user_id"], session["session_id"])
        return {
            "ok": True,
            "code_id": code_id,
            "code": raw_code,
            "code_hint": code_hint,
            "owner_username": session["username"],
            "created_at": created_at,
            "expires_at": expires_at,
            "ttl_seconds": ttl_seconds,
            "single_use": True,
            "simulated_code": True,
            "event_id": event_id,
            "account_security_state": security_state,
            "jepa_assessment": assessment,
        }

    @app.get("/api/inspection/codes")
    def list_inspection_codes(session=Depends(current_session)):
        if session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/inspection/codes")
            raise HTTPException(status_code=403, detail="Operator accounts do not hold inspection codes")
        now_dt = datetime.now(timezone.utc)
        with closing(db()) as conn:
            rows = conn.execute(
                """SELECT id,code_hint,created_at,expires_at,status,used_at
                   FROM inspection_codes WHERE owner_user_id=?
                   ORDER BY created_at DESC, rowid DESC LIMIT 15""",
                (session["user_id"],),
            ).fetchall()
        codes = []
        for row in rows:
            item = dict(row)
            if item["status"] == "ACTIVE" and datetime.fromisoformat(item["expires_at"]) <= now_dt:
                item["status"] = "EXPIRED"
            codes.append(item)
        return {"codes": codes}

    @app.post("/api/inspection/verify")
    def verify_inspection_code(body: InspectionVerifyBody, session=Depends(require_csrf)):
        if session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/inspection/verify")
            raise HTTPException(status_code=403, detail="Operator accounts cannot submit inspection verification codes")
        submitted = body.code.strip().upper()
        if not submitted:
            raise HTTPException(status_code=422, detail="Verification code is required.")
        submitted_hash = hashlib.sha256(submitted.encode("utf-8")).hexdigest()
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat(timespec="seconds")

        outcome = ""
        detail = ""
        http_status = 200
        event_id = None
        code_id = None
        expected_owner_username = None

        with closing(db()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            account = conn.execute(
                "SELECT security_state FROM accounts WHERE user_id=?", (session["user_id"],)
            ).fetchone()
            if account and account["security_state"] == "LOCKDOWN":
                conn.rollback()
                raise HTTPException(status_code=423, detail="Account is in LOCKDOWN; inspection verification is blocked.")
            row = conn.execute(
                """SELECT c.*, u.username AS owner_username
                   FROM inspection_codes c JOIN users u ON u.id=c.owner_user_id
                   WHERE c.code_hash=?""",
                (submitted_hash,),
            ).fetchone()
            if not row:
                outcome = "invalid"
                http_status = 400
                detail = "Verification code was not recognized."
                event_id = add_event(
                    conn,
                    "inspection_code_invalid",
                    user_id=session["user_id"],
                    source_account=session["user_id"],
                    metadata={"reason": "unknown_verification_code", "simulated_code": True},
                )
            elif row["status"] in ("USED", "COMPROMISED") or row["used_at"] is not None:
                code_id = row["id"]
                expected_owner_username = row["owner_username"]
                outcome = "replay"
                http_status = 409
                detail = "Single-use verification code has already been used or invalidated."
                event_id = add_event(
                    conn,
                    "inspection_code_replay",
                    user_id=session["user_id"],
                    source_account=session["user_id"],
                    metadata={
                        "code_id": row["id"],
                        "code_hint": row["code_hint"],
                        "prior_status": row["status"],
                        "expected_owner_username": row["owner_username"],
                        "cross_account": row["owner_user_id"] != session["user_id"],
                        "simulated_code": True,
                    },
                )
            elif row["status"] == "EXPIRED" or datetime.fromisoformat(row["expires_at"]) <= now_dt:
                code_id = row["id"]
                expected_owner_username = row["owner_username"]
                outcome = "expired"
                http_status = 410
                detail = "Verification code has expired."
                if row["status"] == "ACTIVE":
                    conn.execute("UPDATE inspection_codes SET status='EXPIRED' WHERE id=?", (row["id"],))
                event_id = add_event(
                    conn,
                    "inspection_code_expired",
                    user_id=session["user_id"],
                    source_account=session["user_id"],
                    metadata={
                        "code_id": row["id"],
                        "code_hint": row["code_hint"],
                        "expires_at": row["expires_at"],
                        "expected_owner_username": row["owner_username"],
                        "cross_account": row["owner_user_id"] != session["user_id"],
                        "simulated_code": True,
                    },
                )
            elif row["owner_user_id"] != session["user_id"]:
                code_id = row["id"]
                expected_owner_username = row["owner_username"]
                outcome = "mismatch"
                http_status = 403
                detail = (
                    f"Account mismatch recorded: verification code belongs to {row['owner_username']}, "
                    f"not {session['username']}."
                )
                conn.execute(
                    "UPDATE inspection_codes SET status='COMPROMISED', used_at=?, used_by_user_id=? WHERE id=?",
                    (now_iso, session["user_id"], row["id"]),
                )
                event_id = add_event(
                    conn,
                    "inspection_code_mismatch",
                    user_id=session["user_id"],
                    source_account=session["user_id"],
                    metadata={
                        "code_id": row["id"],
                        "code_hint": row["code_hint"],
                        "expected_owner_user_id": row["owner_user_id"],
                        "expected_owner_username": row["owner_username"],
                        "attempted_by_username": session["username"],
                        "mismatch_type": "wrong_account_verification_code",
                        "simulated_code": True,
                    },
                )
            else:
                code_id = row["id"]
                expected_owner_username = row["owner_username"]
                outcome = "verified"
                http_status = 200
                detail = "Single-use verification code verified for your account."
                conn.execute(
                    "UPDATE inspection_codes SET status='USED', used_at=?, used_by_user_id=? WHERE id=?",
                    (now_iso, session["user_id"], row["id"]),
                )
                event_id = add_event(
                    conn,
                    "inspection_code_verified",
                    user_id=session["user_id"],
                    source_account=session["user_id"],
                    metadata={
                        "code_id": row["id"],
                        "code_hint": row["code_hint"],
                        "simulated_code": True,
                    },
                )
            conn.commit()

        assessment = run_assessment(session["user_id"], event_id)
        security_state, session_revoked = _account_posture(session["user_id"], session["session_id"])
        payload = {
            "ok": outcome == "verified",
            "verified": outcome == "verified",
            "outcome": outcome,
            "detail": detail,
            "code_id": code_id,
            "event_id": event_id,
            "expected_owner_username": expected_owner_username,
            "account_security_state": security_state,
            "session_revoked": session_revoked,
            "jepa_assessment": assessment,
        }
        if http_status != 200:
            return JSONResponse(status_code=http_status, content=payload)
        return payload

    @app.post("/api/demo/register")
    def register_demo_account(body: RegisterDemoBody):
        username = body.username.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{3,40}", username):
            raise HTTPException(status_code=422, detail="Username must be 3-40 letters, digits, underscores, or hyphens.")
        with closing(db()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()
            if existing:
                conn.rollback()
                raise HTTPException(status_code=409, detail="Demo username already exists.")
            user_id = str(uuid.uuid4())
            now = utc_now()
            conn.execute(
                "INSERT INTO users(id,username,password_hash,is_operator,created_at) VALUES(?,?,?,0,?)",
                (user_id, username, hash_password(body.password), now),
            )
            conn.execute(
                "INSERT INTO accounts(user_id,balance,security_state) VALUES(?,1000,'NOMINAL')",
                (user_id,),
            )
            add_event(
                conn,
                "account_created",
                user_id=user_id,
                source_account=user_id,
                metadata={
                    "username": username,
                    "source": "demo_self_registration",
                    "test_mode": False,
                    "initial_balance": 1000,
                    "initial_security_state": "NOMINAL",
                },
            )
            conn.commit()
        return {"ok": True, "username": username, "balance": 1000, "security_state": "NOMINAL"}

    @app.get("/api/demo/users")
    def list_demo_users(session=Depends(current_session)):
        with closing(db()) as conn:
            rows = conn.execute(
                "SELECT username FROM users WHERE is_operator=0 ORDER BY username"
            ).fetchall()
        return {"users": [row["username"] for row in rows if row["username"] != session["username"]]}

    @app.post("/api/login")
    def login(body: LoginBody, response: Response):
        with closing(db()) as conn:
            user = conn.execute("SELECT * FROM users WHERE username=?", (body.username,)).fetchone()
            if not user or not verify_password(body.password, user["password_hash"]):
                event_id = add_event(conn, "login_failure", user_id=None,
                          source_account=user["id"] if user and not user["is_operator"] else None,
                          metadata={"username": body.username})
                failed_user_id = user["id"] if user and not user["is_operator"] else None
                user = None
            else:
                event_id = add_event(conn, "login_success", user_id=user["id"],
                                     source_account=user["id"] if not user["is_operator"] else None,
                                     metadata={"username": user["username"]})
                failed_user_id = None
        if not user:
            if failed_user_id:
                run_assessment(failed_user_id, event_id)
            raise HTTPException(status_code=401, detail="Invalid username or password")

        if not user["is_operator"]:
            run_assessment(user["id"], event_id)
            with closing(db()) as conn:
                account = conn.execute("SELECT security_state FROM accounts WHERE user_id=?", (user["id"],)).fetchone()
            if account and account["security_state"] == "LOCKDOWN":
                raise HTTPException(status_code=423, detail="Account remains in LOCKDOWN; the existing session policy requires successful recovery before sign-in.")

        # Only create the server-side session after the initial actual assessment.
        raw_token = new_session_token()
        csrf_token = new_csrf_token()
        session_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        with closing(db()) as conn:
            conn.execute(
                "INSERT INTO sessions(id,token_hash,csrf_token,user_id,created_at,expires_at) VALUES(?,?,?,?,?,?)",
                (session_id, token_digest(raw_token), csrf_token, user["id"], now.isoformat(timespec="seconds"),
                 (now + timedelta(hours=SESSION_HOURS)).isoformat(timespec="seconds")),
            )
            creation_event_id = add_event(conn, "session_creation", user_id=user["id"],
                                          source_account=user["id"] if not user["is_operator"] else None,
                                          metadata={"session_id": session_id})
        if not user["is_operator"]:
            run_assessment(user["id"], creation_event_id)
            with closing(db()) as conn:
                active = conn.execute("SELECT revoked_at FROM sessions WHERE id=?", (session_id,)).fetchone()
                account = conn.execute("SELECT security_state FROM accounts WHERE user_id=?", (user["id"],)).fetchone()
            if not active or active["revoked_at"] or (account and account["security_state"] == "LOCKDOWN"):
                raise HTTPException(status_code=423, detail="The actual governance decision placed this account in LOCKDOWN; the new session was revoked.")
        response.set_cookie(COOKIE_NAME, raw_token, httponly=True,
                            secure=os.getenv("SECURECREDITS_HTTPS", "0") == "1",
                            samesite="strict", max_age=SESSION_HOURS * 3600, path="/")
        return {"ok": True, "user": {"username": user["username"], "is_operator": bool(user["is_operator"])}, "csrf_token": csrf_token}

    @app.get("/api/session")
    def get_session(session=Depends(current_session)):
        return {"user": {"username": session["username"], "is_operator": bool(session["is_operator"])},
                "csrf_token": session["csrf_token"]}

    @app.post("/api/logout")
    def logout(response: Response, session=Depends(require_csrf)):
        now = utc_now()
        with closing(db()) as conn:
            conn.execute("UPDATE sessions SET revoked_at=? WHERE id=? AND revoked_at IS NULL", (now, session["session_id"]))
            event_id = add_event(conn, "logout", user_id=session["user_id"],
                      source_account=session["user_id"] if not session["is_operator"] else None,
                      metadata={"session_id": session["session_id"]})
            if not session["is_operator"]:
                add_event(conn, "session_revocation", user_id=session["user_id"],
                          source_account=session["user_id"],
                          metadata={"session_id": session["session_id"], "source": "logout", "test_mode": False})
        if not session["is_operator"]:
            run_assessment(session["user_id"], event_id)
        response.delete_cookie(COOKIE_NAME, path="/", httponly=True, samesite="strict")
        return {"ok": True}

    @app.get("/api/account")
    def account(session=Depends(current_session)):
        if session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/account")
            raise HTTPException(status_code=403, detail="Operator account has no credit account")
        with closing(db()) as conn:
            row = conn.execute("""
                SELECT u.username,a.balance,a.security_state FROM accounts a
                JOIN users u ON u.id=a.user_id WHERE a.user_id=?
            """, (session["user_id"],)).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail="Account not found")
            event_id = add_event(conn, "balance_view", user_id=session["user_id"], source_account=session["user_id"],
                      metadata={"security_state": row["security_state"]})
        assessment = run_assessment(session["user_id"], event_id)
        if assessment is None:
            with closing(db()) as conn:
                assessment = latest_assessment(conn, session["user_id"])
        return {**dict(row), "jepa_assessment": assessment}

    @app.get("/api/transactions")
    def transactions(session=Depends(current_session)):
        if session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/transactions")
            raise HTTPException(status_code=403, detail="Operator account has no transaction history")
        with closing(db()) as conn:
            rows = conn.execute("""
                SELECT t.id,t.created_at,t.amount,
                       su.username AS source_username,du.username AS destination_username,
                       t.source_account,t.destination_account
                FROM transactions t JOIN users su ON su.id=t.source_account
                JOIN users du ON du.id=t.destination_account
                WHERE t.source_account=? OR t.destination_account=?
                ORDER BY t.created_at DESC LIMIT 100
            """, (session["user_id"], session["user_id"])).fetchall()
            holds = conn.execute("""
                SELECT h.id,h.created_at,h.amount,h.status,h.rule_code,
                       su.username AS source_username,du.username AS destination_username,
                       h.source_account,h.destination_account
                FROM transaction_holds h JOIN users su ON su.id=h.source_account
                JOIN users du ON du.id=h.destination_account
                WHERE h.source_account=? OR h.destination_account=?
                ORDER BY h.created_at DESC LIMIT 100
            """, (session["user_id"], session["user_id"])).fetchall()
            event_id = add_event(conn, "transaction_history_view", user_id=session["user_id"],
                                 source_account=session["user_id"], metadata={"record_count": len(rows), "pending_review_count": len(holds)})
        assessment = run_assessment(session["user_id"], event_id)
        if assessment is None:
            with closing(db()) as conn:
                assessment = latest_assessment(conn, session["user_id"])
        return {"transactions": [dict(row) for row in rows], "pending_reviews": [dict(row) for row in holds], "jepa_assessment": assessment}

    @app.post("/api/transfers")
    def transfer(response: Response, raw_body: dict[str, Any] = Body(...), session=Depends(require_csrf)):
        if session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/transfers")
            raise HTTPException(status_code=403, detail="Operator accounts cannot transfer credits")
        tampered_keys = sorted(TAMPERED_TRANSFER_KEYS.intersection(raw_body.keys()))
        tampered_action = str(raw_body.get("action") or "").strip().lower()
        if tampered_keys or tampered_action in TAMPERED_TRANSFER_ACTIONS:
            return _reject_credit_modification(
                session=session,
                endpoint="/api/transfers",
                raw_amount=raw_body.get("amount"),
                metadata={
                    "tampered_fields": tampered_keys,
                    "tampered_action": tampered_action or None,
                    "attempted_destination": str(raw_body.get("destination_username") or "")[:64] or None,
                    "client_payload_keys": sorted(str(k) for k in raw_body.keys())[:20],
                    "simulated_devtools_attack": bool(raw_body.get("simulated_devtools_attack")),
                    "reason": "Tampered client transfer parameters rejected by server authorization",
                },
                detail="Unauthorized credit modification rejected: tampered transfer authorization or balance fields are not permitted.",
            )
        try:
            body = TransferBody.model_validate(raw_body)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=json.loads(exc.json())) from exc
        source_id = session["user_id"]
        failure = None
        event_id = None
        held_transfer = None
        with closing(db()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            source_account = conn.execute("SELECT security_state FROM accounts WHERE user_id=?", (source_id,)).fetchone()
            dest = conn.execute("SELECT id FROM users WHERE username=? AND is_operator=0", (body.destination_username,)).fetchone()
            latest = conn.execute("SELECT decision_allowed,reason FROM jepa_assessments WHERE account_user_id=? AND status='scored' ORDER BY timestamp DESC,rowid DESC LIMIT 1", (source_id,)).fetchone()
            if source_account and source_account["security_state"] == "LOCKDOWN":
                failure = ("Account is in LOCKDOWN; transfers are blocked.", 423)
            elif source_account and source_account["security_state"] == "ISLAND":
                failure = ("Account is in ISLAND isolation mode (PDP offline); routine transfers are denied.", 403)
            elif source_account and source_account["security_state"] == "DEGRADED":
                if latest and latest["decision_allowed"] == 0:
                    failure = (f"RO-TDM denied this transfer (DEGRADED): {latest['reason']}", 403)
                else:
                    failure = ("Account is in DEGRADED security state; credit transfers are restricted until review/recovery.", 403)
            elif latest and latest["decision_allowed"] == 0:
                failure = (f"RO-TDM denied this transfer: {latest['reason']}", 403)
            def failed(reason: str, status: int = 400):
                nonlocal event_id, failure
                failure = (reason, status)
                event_id = add_event(conn, "transfer_failure", user_id=source_id, source_account=source_id,
                          destination_account=dest["id"] if dest else None,
                          amount=body.amount if isinstance(body.amount, int) else None,
                          metadata={"reason": reason, "destination_username": body.destination_username})
            if failure:
                failed(*failure)
            elif body.amount <= 0:
                failed("Transfer amount must be a positive integer")
            elif not dest:
                failed("Destination demo user not found")
            elif dest["id"] == source_id:
                failed("Transfers to the same account are not allowed")
            else:
                source = conn.execute("SELECT balance FROM accounts WHERE user_id=?", (source_id,)).fetchone()
                if not source or source["balance"] < body.amount:
                    failed("Insufficient balance")
                elif body.amount == source["balance"]:
                    now = utc_now()
                    hold_id = str(uuid.uuid4())
                    metadata = {
                        "rule_code": "FULL_AVAILABLE_BALANCE_REVIEW",
                        "source": "server_side_transaction_policy",
                        "model_detected": False,
                        "jepa_decision_used_for_hold": False,
                        "note": "Whole available balance held for review; no credits moved.",
                    }
                    conn.execute(
                        "INSERT INTO transaction_holds(id,source_account,destination_account,amount,created_at,status,rule_code,metadata) VALUES(?,?,?,?,?,'PENDING_REVIEW',?,?)",
                        (hold_id, source_id, dest["id"], body.amount, now, "FULL_AVAILABLE_BALANCE_REVIEW", json.dumps(metadata, sort_keys=True)),
                    )
                    event_id = add_event(conn, "transfer_held", user_id=source_id, source_account=source_id,
                                         destination_account=dest["id"], amount=body.amount,
                                         metadata={**metadata, "hold_id": hold_id, "destination_username": body.destination_username,
                                                   "result": "PENDING_REVIEW"})
                    held_transfer = {"hold_id": hold_id, "created_at": now}
                else:
                    now = utc_now()
                    conn.execute("UPDATE accounts SET balance=balance-? WHERE user_id=? AND balance>=?", (body.amount, source_id, body.amount))
                    conn.execute("UPDATE accounts SET balance=balance+? WHERE user_id=?", (body.amount, dest["id"]))
                    tx_id = str(uuid.uuid4())
                    conn.execute("INSERT INTO transactions(id,source_account,destination_account,amount,created_at) VALUES(?,?,?,?,?)",
                                 (tx_id, source_id, dest["id"], body.amount, now))
                    event_id = add_event(conn, "credit_transfer", user_id=source_id, source_account=source_id,
                                         destination_account=dest["id"], amount=body.amount,
                                         metadata={"transaction_id": tx_id, "destination_username": body.destination_username})
            conn.commit()
        if held_transfer:
            response.status_code = 202
            return {
                "ok": True, "held": True, "hold_id": held_transfer["hold_id"],
                "amount": body.amount, "destination_username": body.destination_username,
                "status": "PENDING_REVIEW", "hold_reason": "FULL_AVAILABLE_BALANCE_REVIEW",
                "model_detected": False,
                "message": "The transfer is held for review by the full-balance transaction policy. No credits were moved.",
            }
        if failure:
            run_assessment(source_id, event_id)
            raise HTTPException(status_code=failure[1], detail=failure[0])
        assessment = run_assessment(source_id, event_id)
        return {"ok": True, "transaction_id": tx_id, "amount": body.amount,
                "destination_username": body.destination_username, "transfer_permitted": True,
                "jepa_assessment": assessment}

    @app.get("/api/monitoring")
    def monitoring(session=Depends(require_operator)):
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(db()) as conn:
            users = conn.execute("""
                SELECT u.id,u.username,u.is_operator,a.balance,a.security_state,
                       EXISTS(SELECT 1 FROM sessions s WHERE s.user_id=u.id AND s.revoked_at IS NULL AND s.expires_at>?) AS logged_in,
                       (SELECT COUNT(*) FROM sessions s WHERE s.user_id=u.id AND s.revoked_at IS NULL AND s.expires_at>?) AS active_session_count,
                       (SELECT COUNT(*) FROM sessions s WHERE s.user_id=u.id AND s.revoked_at IS NOT NULL) AS revoked_session_count,
                       (SELECT MAX(s.revoked_at) FROM sessions s WHERE s.user_id=u.id AND s.revoked_at IS NOT NULL) AS last_revoked_at
                FROM users u JOIN accounts a ON a.user_id=u.id ORDER BY u.username
            """, (now, now)).fetchall()
            events = conn.execute("""
                SELECT e.*,u.username FROM events e LEFT JOIN users u ON u.id=e.user_id
                ORDER BY e.timestamp DESC, e.rowid DESC LIMIT 40
            """).fetchall()
            states = conn.execute("""
                SELECT a.id,a.timestamp,a.previous_state,a.new_state,a.metadata,
                       actor.username AS actor_username,target.username AS target_username
                FROM security_state_audit a JOIN users actor ON actor.id=a.actor_user_id
                JOIN users target ON target.id=a.account_user_id
                ORDER BY a.timestamp DESC, a.rowid DESC LIMIT 40
            """).fetchall()
            actions = conn.execute("""
                SELECT a.id,a.timestamp,a.action_type,a.metadata,actor.username AS actor_username,
                       target.username AS target_username
                FROM security_actions a JOIN users actor ON actor.id=a.actor_user_id
                LEFT JOIN users target ON target.id=a.target_user_id
                ORDER BY a.timestamp DESC, a.rowid DESC LIMIT 20
            """).fetchall()
            assessments = conn.execute("""
                SELECT a.*,u.username FROM jepa_assessments a
                JOIN users u ON u.id=a.account_user_id
                ORDER BY a.timestamp DESC,a.rowid DESC LIMIT 30
            """).fetchall()
            ip_events = conn.execute("""
                SELECT e.id,e.timestamp,COALESCE(e.user_id,src.id) AS attributed_user_id,
                       e.event_type,e.metadata,COALESCE(u.username,src.username) AS username,
                       a.status AS assessment_status,a.threat_score,a.assurance_score,
                       a.governance_state,a.decision_allowed,a.reason
                FROM events e LEFT JOIN users u ON u.id=e.user_id
                LEFT JOIN users src ON src.id=e.source_account
                LEFT JOIN jepa_assessments a ON a.trigger_event_id=e.id
                ORDER BY e.timestamp DESC,e.rowid DESC LIMIT 120
            """).fetchall()
        def event_dict(row):
            data = dict(row)
            data["metadata"] = json.loads(data["metadata"])
            return data
        def assessment_dict(row):
            data = dict(row)
            data["metadata"] = json.loads(data["metadata"])
            data["decision_allowed"] = None if data["decision_allowed"] is None else bool(data["decision_allowed"])
            return _enrich_assessment_fields(data)
        ip_groups = {}
        for row in ip_events:
            item = dict(row)
            metadata = json.loads(item.pop("metadata") or "{}")
            ip = metadata.get("client_ip")
            if not ip:
                continue
            group = ip_groups.setdefault(ip, {"ip_address": ip, "event_count": 0,
                "users": set(), "user_ids": set(), "latest_activity": None, "latest_event": None,
                "max_linked_threat_score": None, "latest_threat_score": None,
                "latest_assurance_score": None, "latest_ro_tdm_state": None,
                "latest_username": None, "ip_rating_state": None,
                "ip_rating_user": None, "ip_rating_user_id": None,
                "ip_rating_decision_allowed": None,
                "latest_decision_allowed": None, "latest_inference_status": None,
                "rating_basis": "maximum actual JEPA threat score linked to events from this IP"})
            group["event_count"] += 1
            if item["username"]:
                group["users"].add(item["username"])
            if item["attributed_user_id"]:
                group["user_ids"].add(item["attributed_user_id"])
            if group["latest_event"] is None:
                group["latest_activity"] = item["timestamp"]
                group["latest_event"] = item["event_type"]
                group["latest_username"] = item["username"]
                group["latest_threat_score"] = item["threat_score"]
                group["latest_assurance_score"] = item["assurance_score"]
                group["latest_ro_tdm_state"] = item["governance_state"]
                group["latest_decision_allowed"] = (None if item["decision_allowed"] is None
                                                      else bool(item["decision_allowed"]))
                group["latest_inference_status"] = item["assessment_status"]
            score = item["threat_score"]
            if item["assessment_status"] == "scored" and score is not None:
                old = group["max_linked_threat_score"]
                if old is None or float(score) > old:
                    group["max_linked_threat_score"] = float(score)
                    group["ip_rating_state"] = item["governance_state"]
                    group["ip_rating_user"] = item["username"]
                    group["ip_rating_user_id"] = item["attributed_user_id"]
                    group["ip_rating_decision_allowed"] = (None if item["decision_allowed"] is None
                                                            else bool(item["decision_allowed"]))
        ip_activity = []
        for group in ip_groups.values():
            group["users"] = sorted(group["users"])
            group["user_ids"] = sorted(group["user_ids"])
            ip_activity.append(group)
        return {
            "accounts": [dict(row) for row in users],
            "recent_events": [event_dict(row) for row in events],
            "security_state_changes": [event_dict(row) for row in states],
            "recent_security_actions": [event_dict(row) for row in actions],
            "latest_assessments": [assessment_dict(row) for row in assessments],
            "ip_activity": ip_activity,
            "security_states": SECURITY_STATES,
            "test_mode": True,
            "manual_controls_test_mode": True,
            "actual_inference_configured": True,
            "jepa_runtime": app.state.jepa_service.runtime_status(),
            "app_jepa_runtime": (
                app.state.live_jepa_service.runtime_status()
                if getattr(app.state, "live_jepa_service", None) is not None else None
            ),
        }

    @app.post("/api/monitoring/assess")
    def manual_assessment(body: AssessmentBody, session=Depends(require_csrf)):
        if not session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/monitoring/assess")
            raise HTTPException(status_code=403, detail="Operator access required")
        with closing(db()) as conn:
            target = conn.execute("SELECT id FROM users WHERE username=? AND is_operator=0", (body.username,)).fetchone()
        if not target:
            raise HTTPException(status_code=404, detail="Demo account not found")
        result = run_assessment(target["id"], None)
        return {"ok": True, "username": body.username, "assessment": result,
                "manual_request": True, "test_mode": False}

    @app.post("/api/monitoring/recover")
    def approve_recovery(body: RecoveryBody, session=Depends(require_csrf)):
        if not session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/monitoring/recover")
            raise HTTPException(status_code=403, detail="Operator access required")
        with closing(db()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            target = conn.execute(
                "SELECT u.id,a.security_state FROM users u JOIN accounts a ON a.user_id=u.id WHERE u.username=? AND u.is_operator=0",
                (body.username,),
            ).fetchone()
            if not target:
                conn.rollback()
                raise HTTPException(status_code=404, detail="Demo account not found")
            if target["security_state"] != "LOCKDOWN":
                conn.rollback()
                raise HTTPException(status_code=409, detail="Administrator recovery applies only to accounts in LOCKDOWN")
            now = utc_now()
            metadata = {
                "source": "administrator_recovery_approval",
                "admin_approved": True,
                "test_mode": False,
                "reason": body.reason,
                "requires_fresh_login": True,
                "existing_sessions_restored": False,
            }
            conn.execute("UPDATE accounts SET security_state='NOMINAL' WHERE user_id=?", (target["id"],))
            conn.execute(
                "INSERT INTO security_state_audit(id,timestamp,actor_user_id,account_user_id,previous_state,new_state,metadata) VALUES(?,?,?,?,?,?,?)",
                (str(uuid.uuid4()), now, session["user_id"], target["id"], "LOCKDOWN", "NOMINAL", json.dumps(metadata, sort_keys=True)),
            )
            conn.execute(
                "INSERT INTO security_actions(id,timestamp,actor_user_id,action_type,target_user_id,metadata) VALUES(?,?,?,?,?,?)",
                (str(uuid.uuid4()), now, session["user_id"], "administrator_recovery_approval", target["id"], json.dumps(metadata, sort_keys=True)),
            )
            add_event(conn, "security_state_change", user_id=session["user_id"], source_account=target["id"],
                      metadata={**metadata, "from": "LOCKDOWN", "to": "NOMINAL"})
            conn.commit()
        return {"ok": True, "username": body.username, "security_state": "NOMINAL",
                "admin_approved": True, "existing_sessions_restored": False,
                "next_step": "The account holder must log in again; login triggers a fresh model assessment."}

    @app.post("/api/monitoring/restore-state")
    def restore_non_lockdown_state(body: RecoveryBody, session=Depends(require_csrf)):
        if not session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/monitoring/restore-state")
            raise HTTPException(status_code=403, detail="Operator access required")
        with closing(db()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            target = conn.execute(
                "SELECT u.id,a.security_state FROM users u JOIN accounts a ON a.user_id=u.id WHERE u.username=? AND u.is_operator=0",
                (body.username,),
            ).fetchone()
            if not target:
                conn.rollback()
                raise HTTPException(status_code=404, detail="Demo account not found")
            prev = target["security_state"]
            if prev == "LOCKDOWN":
                conn.rollback()
                raise HTTPException(status_code=409, detail="LOCKDOWN accounts must use administrator LOCKDOWN recovery (/api/monitoring/recover)")
            if prev == "NOMINAL":
                conn.rollback()
                raise HTTPException(status_code=409, detail="Account is already NOMINAL")
            now = utc_now()
            revoked = conn.execute("UPDATE sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL", (now, target["id"])).rowcount
            metadata = {
                "source": "administrator_state_restore",
                "admin_approved": True,
                "test_mode": False,
                "reason": body.reason,
                "from_state": prev,
                "to_state": "NOMINAL",
                "revoked_session_count": revoked,
                "requires_fresh_login": True,
                "existing_sessions_restored": False,
            }
            conn.execute("UPDATE accounts SET security_state='NOMINAL' WHERE user_id=?", (target["id"],))
            conn.execute(
                "INSERT INTO security_state_audit(id,timestamp,actor_user_id,account_user_id,previous_state,new_state,metadata) VALUES(?,?,?,?,?,?,?)",
                (str(uuid.uuid4()), now, session["user_id"], target["id"], prev, "NOMINAL", json.dumps(metadata, sort_keys=True)),
            )
            conn.execute(
                "INSERT INTO security_actions(id,timestamp,actor_user_id,action_type,target_user_id,metadata) VALUES(?,?,?,?,?,?)",
                (str(uuid.uuid4()), now, session["user_id"], "administrator_state_restore", target["id"], json.dumps(metadata, sort_keys=True)),
            )
            add_event(conn, "security_state_change", user_id=session["user_id"], source_account=target["id"],
                      metadata={**metadata, "from": prev, "to": "NOMINAL"})
            if revoked:
                add_event(conn, "session_revocation", user_id=session["user_id"], source_account=target["id"], metadata=metadata)
            conn.commit()
        return {"ok": True, "username": body.username, "previous_state": prev, "security_state": "NOMINAL",
                "admin_approved": True, "revoked_session_count": revoked, "existing_sessions_restored": False}

    @app.post("/api/monitoring/simulate-pdp-outage")
    def simulate_pdp_outage(body: SimulateOutageBody, session=Depends(require_csrf)):
        if not session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/monitoring/simulate-pdp-outage")
            raise HTTPException(status_code=403, detail="Operator access required")
        with closing(db()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            target = conn.execute(
                "SELECT u.id,a.security_state FROM users u JOIN accounts a ON a.user_id=u.id WHERE u.username=? AND u.is_operator=0",
                (body.username,),
            ).fetchone()
            if not target:
                conn.rollback()
                raise HTTPException(status_code=404, detail="Demo account not found")
            latest = conn.execute(
                "SELECT threat_score,assurance_score FROM jepa_assessments WHERE account_user_id=? AND status='scored' ORDER BY timestamp DESC,rowid DESC LIMIT 1",
                (target["id"],),
            ).fetchone()
            previous = target["security_state"]
            used_real_scores = latest is not None and latest["threat_score"] is not None and latest["assurance_score"] is not None
            threat = float(latest["threat_score"]) if used_real_scores else 0.0
            assurance = float(latest["assurance_score"]) if used_real_scores else 1.0
            risk_threshold = _threshold("SECURECREDITS_JEPA_RISK_THRESHOLD", 0.45)
            lockdown_threshold = _threshold("SECURECREDITS_JEPA_LOCKDOWN_THRESHOLD", 0.95)
            policy = TrustDegradationModel(
                initial_state=TrustState[previous],
                risk_threshold=risk_threshold,
                lockdown_threshold=lockdown_threshold,
            )
            decision = policy.evaluate(
                assurance_score=assurance,
                threat_score=threat,
                pdp_reachable=False,
                safety_critical=False,
                cached_policy_valid=True,
            )
            next_state = decision.state.name
            now = utc_now()
            metadata = {
                "test_mode": True,
                "source": "pdp_outage_simulation",
                "pdp_reachable": False,
                "jepa_inference": False,
                "used_real_model_scores": used_real_scores,
                "threat_score": threat if used_real_scores else None,
                "assurance_score": assurance if used_real_scores else None,
                "allow_request": bool(decision.allow_request),
                "from_state": previous,
                "to_state": next_state,
                "reason": f"{body.reason} ({decision.reason})",
                "actor_label": f"TEST MODE · {session['username']} (PDP Outage Simulation)",
            }
            if previous != next_state:
                conn.execute("UPDATE accounts SET security_state=? WHERE user_id=?", (next_state, target["id"]))
                conn.execute(
                    "INSERT INTO security_state_audit(id,timestamp,actor_user_id,account_user_id,previous_state,new_state,metadata) VALUES(?,?,?,?,?,?,?)",
                    (str(uuid.uuid4()), now, session["user_id"], target["id"], previous, next_state, json.dumps(metadata, sort_keys=True)),
                )
                add_event(conn, "security_state_change", user_id=session["user_id"], source_account=target["id"],
                          metadata={**metadata, "from": previous, "to": next_state})
            conn.execute(
                "INSERT INTO security_actions(id,timestamp,actor_user_id,action_type,target_user_id,metadata) VALUES(?,?,?,?,?,?)",
                (str(uuid.uuid4()), now, session["user_id"], "pdp_outage_simulation", target["id"], json.dumps(metadata, sort_keys=True)),
            )
            conn.commit()
        return {"ok": True, "username": body.username, "previous_state": previous, "security_state": next_state,
                "allow_request": bool(decision.allow_request), "ro_tdm_reason": decision.reason,
                "used_real_model_scores": used_real_scores, "threat_score": threat if used_real_scores else None,
                "assurance_score": assurance if used_real_scores else None, "test_mode": True}

    @app.post("/api/monitoring/security-state")
    def set_security_state(body: StateBody, session=Depends(require_csrf)):
        if not session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/monitoring/security-state")
            raise HTTPException(status_code=403, detail="Operator access required")
        if body.state not in SECURITY_STATES:
            raise HTTPException(status_code=422, detail="Unknown security state")
        with closing(db()) as conn:
            target = conn.execute("SELECT u.id,a.security_state FROM users u JOIN accounts a ON a.user_id=u.id WHERE u.username=?", (body.username,)).fetchone()
            if not target:
                raise HTTPException(status_code=404, detail="Demo account not found")
            previous = target["security_state"]
            revoked_sessions = 0
            if previous != body.state:
                metadata = {"test_mode": True, "reason": body.reason, "source": "manual_operator_control", "jepa_inference": False}
                conn.execute("UPDATE accounts SET security_state=? WHERE user_id=?", (body.state, target["id"]))
                conn.execute("INSERT INTO security_state_audit(id,timestamp,actor_user_id,account_user_id,previous_state,new_state,metadata) VALUES(?,?,?,?,?,?,?)",
                             (str(uuid.uuid4()), utc_now(), session["user_id"], target["id"], previous, body.state, json.dumps(metadata, sort_keys=True)))
                action_id = str(uuid.uuid4())
                conn.execute("INSERT INTO security_actions(id,timestamp,actor_user_id,action_type,target_user_id,metadata) VALUES(?,?,?,?,?,?)",
                             (action_id, utc_now(), session["user_id"], "security_state_change", target["id"], json.dumps(metadata, sort_keys=True)))
                add_event(conn, "security_state_change", user_id=session["user_id"], source_account=target["id"],
                          metadata={**metadata, "from": previous, "to": body.state})
                if body.state == "LOCKDOWN":
                    now = utc_now()
                    cursor = conn.execute("UPDATE sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL", (now, target["id"]))
                    revoked_sessions = cursor.rowcount
                    revoke_metadata = {"revoked_session_count": revoked_sessions, "test_mode": True,
                                       "source": "manual_operator_control", "reason": body.reason}
                    conn.execute("INSERT INTO security_actions(id,timestamp,actor_user_id,action_type,target_user_id,metadata) VALUES(?,?,?,?,?,?)",
                                 (str(uuid.uuid4()), now, session["user_id"], "manual_test_lockdown_session_revocation", target["id"], json.dumps(revoke_metadata, sort_keys=True)))
                    add_event(conn, "session_revocation", user_id=session["user_id"], source_account=target["id"],
                              metadata=revoke_metadata)
        return {"ok": True, "username": body.username, "previous_state": previous, "security_state": body.state,
                "revoked_sessions": revoked_sessions, "test_mode": True}

    @app.post("/api/monitoring/revoke-sessions")
    def revoke_sessions(body: RevokeBody, session=Depends(require_csrf)):
        if not session["is_operator"]:
            log_authenticated_unauthorized(session, "/api/monitoring/revoke-sessions")
            raise HTTPException(status_code=403, detail="Operator access required")
        with closing(db()) as conn:
            target = conn.execute("SELECT id FROM users WHERE username=? AND is_operator=0", (body.username,)).fetchone()
            if not target:
                raise HTTPException(status_code=404, detail="Demo user not found")
            now = utc_now()
            cursor = conn.execute("UPDATE sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL", (now, target["id"]))
            count = cursor.rowcount
            metadata = json.dumps({"revoked_session_count": count, "test_mode": True}, sort_keys=True)
            conn.execute("INSERT INTO security_actions(id,timestamp,actor_user_id,action_type,target_user_id,metadata) VALUES(?,?,?,?,?,?)",
                         (str(uuid.uuid4()), now, session["user_id"], "session_revocation", target["id"], metadata))
            add_event(conn, "session_revocation", user_id=session["user_id"], source_account=target["id"], metadata=json.loads(metadata))
        return {"ok": True, "username": body.username, "revoked_sessions": count}

    return app


app = create_app()

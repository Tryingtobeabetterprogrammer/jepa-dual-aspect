"""Persistence and enforcement bridge from genuine model scores into RO-TDM."""
from __future__ import annotations

import json
import math
import os
import sys
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.governance.control_plane import TrustDegradationModel, TrustState

from .database import add_event, connect, utc_now


BEHAVIOR_WINDOW_MINUTES = 5
FAILED_LOGIN_BURST_THRESHOLD = 5
HIGH_VALUE_TRANSFER_BURST_THRESHOLD = 3
UNAUTHORIZED_ACCESS_BURST_THRESHOLD = 3
HIGH_VALUE_TRANSFER_BALANCE_FRACTION = 0.80
ABNORMAL_BEHAVIOR_THREAT_FLOOR = 0.85


def _threshold(name: str, default: float) -> float:
    raw = os.getenv(name)
    value = default if raw is None else float(raw)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and within [0, 1]")
    return value


def _pdp_reachable() -> bool:
    raw = os.getenv("SECURECREDITS_PDP_REACHABLE", "1").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError("SECURECREDITS_PDP_REACHABLE must be a boolean value")


def _recent_behavior_signal(
    events: list[dict[str, Any]], account_user_id: str, account_balance: int
) -> dict[str, Any]:
    """Require a repeated, account-linked event pattern before RO-TDM escalates.

    The trained JEPA score is still stored unchanged. A separate, explainable
    burst gate prevents uncalibrated domain-transfer scores from degrading an
    account on ordinary sign-in and page-view activity.
    """
    now = datetime.now(timezone.utc)
    window = timedelta(minutes=BEHAVIOR_WINDOW_MINUTES)
    recent: list[dict[str, Any]] = []
    for event in events:
        try:
            occurred = datetime.fromisoformat(str(event.get("timestamp", "")).replace("Z", "+00:00"))
            if occurred.tzinfo is None:
                occurred = occurred.replace(tzinfo=timezone.utc)
            occurred = occurred.astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        age = now - occurred
        if timedelta(0) <= age <= window:
            recent.append(event)

    failed_logins = [
        event for event in recent
        if event.get("event_type") == "login_failure"
        and event.get("source_account") == account_user_id
    ]
    balance_floor = max(1, math.ceil(max(0, account_balance) * HIGH_VALUE_TRANSFER_BALANCE_FRACTION))
    high_value_transfer_attempts = [
        event for event in recent
        if event.get("event_type") in {"transfer_failure", "transfer_held"}
        and event.get("source_account") == account_user_id
        and isinstance(event.get("amount"), (int, float))
        and event["amount"] >= balance_floor
    ]
    unauthorized_attempts = [
        event for event in recent
        if event.get("event_type") == "unauthorized_access_attempt"
        and (event.get("user_id") == account_user_id or event.get("source_account") == account_user_id)
    ]

    reasons: list[str] = []
    if len(failed_logins) >= FAILED_LOGIN_BURST_THRESHOLD:
        reasons.append(
            f"{len(failed_logins)} failed password attempts in {BEHAVIOR_WINDOW_MINUTES} minutes"
        )
    if len(high_value_transfer_attempts) >= HIGH_VALUE_TRANSFER_BURST_THRESHOLD:
        reasons.append(
            f"{len(high_value_transfer_attempts)} high-value failed/held transfer attempts in {BEHAVIOR_WINDOW_MINUTES} minutes"
        )
    if len(unauthorized_attempts) >= UNAUTHORIZED_ACCESS_BURST_THRESHOLD:
        reasons.append(
            f"{len(unauthorized_attempts)} account-linked unauthorized requests in {BEHAVIOR_WINDOW_MINUTES} minutes"
        )

    active = bool(reasons)
    if active:
        summary = "Behavior gate active: " + "; ".join(reasons)
    else:
        summary = (
            f"No qualifying burst: {len(failed_logins)}/{FAILED_LOGIN_BURST_THRESHOLD} failed logins, "
            f"{len(high_value_transfer_attempts)}/{HIGH_VALUE_TRANSFER_BURST_THRESHOLD} high-value transfer attempts, "
            f"{len(unauthorized_attempts)}/{UNAUTHORIZED_ACCESS_BURST_THRESHOLD} attributed unauthorized requests "
            f"in {BEHAVIOR_WINDOW_MINUTES} minutes"
        )
    return {
        "active": active,
        "window_minutes": BEHAVIOR_WINDOW_MINUTES,
        "failed_login_count": len(failed_logins),
        "failed_login_threshold": FAILED_LOGIN_BURST_THRESHOLD,
        "high_value_transfer_attempt_count": len(high_value_transfer_attempts),
        "high_value_transfer_attempt_threshold": HIGH_VALUE_TRANSFER_BURST_THRESHOLD,
        "high_value_transfer_balance_fraction": HIGH_VALUE_TRANSFER_BALANCE_FRACTION,
        "unauthorized_access_attempt_count": len(unauthorized_attempts),
        "unauthorized_access_attempt_threshold": UNAUTHORIZED_ACCESS_BURST_THRESHOLD,
        "threat_floor": ABNORMAL_BEHAVIOR_THREAT_FLOOR if active else None,
        "reasons": reasons,
        "summary": summary,
    }


def _governance_explanation(
    behavior_signal: dict[str, Any],
    raw_risk: float,
    decision_reason: str,
    app_jepa: dict[str, Any] | None = None,
) -> str:
    parts: list[str] = []
    if behavior_signal["active"]:
        parts.append(behavior_signal["summary"])
    else:
        parts.append(behavior_signal["summary"])
    if app_jepa and app_jepa.get("status") == "scored":
        loss = float(app_jepa["prediction_loss"])
        anomaly = float(app_jepa["anomaly_score"])
        threshold = float(app_jepa["alert_threshold"])
        if anomaly >= 0.90:
            band_desc = "LOCKDOWN policy >= 0.90 triggered"
        elif anomaly >= 0.70:
            band_desc = "ELEVATED band 0.70-0.89"
        else:
            band_desc = f"NORMAL < 0.90 (alert threshold {threshold:.2f})"
        parts.append(
            f"App-domain JEPA loss={loss:.6f}, anomaly={anomaly:.5f} ({band_desc})"
        )
    elif not behavior_signal["active"]:
        parts.append(f"raw JEPA risk {raw_risk:.3f} was recorded without escalation")
    parts.append(decision_reason)
    return "; ".join(parts)


def _post_recovery_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Scope rolling behavior windows after the latest admin-approved recovery to NOMINAL."""
    last_recovery_idx = -1
    for idx, event in enumerate(events):
        if event.get("event_type") != "security_state_change":
            continue
        meta = event.get("metadata")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta) if meta else {}
            except json.JSONDecodeError:
                meta = {}
        if isinstance(meta, dict) and meta.get("admin_approved") is True and meta.get("to") == "NOMINAL":
            last_recovery_idx = idx
    return events[last_recovery_idx + 1:] if last_recovery_idx >= 0 else events


def assess_account(app, account_user_id: str, trigger_event_id: str | None = None) -> dict[str, Any]:
    """Run genuine inference and evaluate RO-TDM without hardcoding outcomes.

    Model errors, malformed inputs, and uncertain sampling are persisted as
    non-scored assessments and never trigger lockdown or transfer denial.
    """
    with closing(connect(app.state.db_path)) as conn:
        account = conn.execute(
            "SELECT security_state,balance FROM accounts WHERE user_id=?", (account_user_id,)
        ).fetchone()
        if not account:
            return {"status": "invalid_input", "reason": "Account does not exist"}
        events = [dict(row) for row in conn.execute(
            """SELECT * FROM events
               WHERE user_id=? OR source_account=? OR destination_account=?
               ORDER BY timestamp DESC,rowid DESC LIMIT 80""",
            (account_user_id, account_user_id, account_user_id),
        ).fetchall()]
    events.reverse()
    account_balance = int(account["balance"])
    scoped_events = _post_recovery_events(events)
    behavior_signal = _recent_behavior_signal(scoped_events, account_user_id, account_balance)
    inference = app.state.jepa_service.score_account(account_user_id, events)
    live_jepa_service = getattr(app.state, "live_jepa_service", None)
    app_jepa = (
        live_jepa_service.score_account(account_user_id, scoped_events, account_balance)
        if live_jepa_service is not None
        else None
    )
    inference["behavior_signal"] = behavior_signal
    if app_jepa is not None:
        inference["app_jepa"] = app_jepa

    graph_status = str(inference.get("status", "uncertain"))
    app_status = str(app_jepa.get("status", "uncertain")) if app_jepa is not None else None
    allowed_statuses = {"scored", "model_unavailable", "invalid_input", "uncertain", "governance_uncertainty"}
    if graph_status not in allowed_statuses:
        graph_status = "uncertain"
        inference["reason"] = f"Inference service returned unsupported status: {inference.get('status')!r}"

    graph_scored = graph_status == "scored"
    app_scored = app_status == "scored"
    status = "scored" if (graph_scored or app_scored) else graph_status
    if not graph_scored and not app_scored and app_status and graph_status == "model_unavailable":
        status = app_status

    current_state = str(account["security_state"])
    decision = None
    next_state = current_state
    allowed = None
    explanation = str(inference.get("reason", ""))
    if not explanation and app_jepa is not None:
        explanation = str(app_jepa.get("reason", ""))

    jepa_prediction_loss: float | None = None
    jepa_anomaly_score: float | None = None
    effective_threat_score: float | None = None
    effective_assurance_score: float | None = None
    raw_threat_score: float | None = None
    raw_assurance_score: float | None = None

    if graph_scored:
        raw_threat_score = float(inference["threat_score"])
        raw_assurance_score = float(inference["assurance_score"])
        jepa_prediction_loss = (
            float(inference["jepa_prediction_loss"])
            if inference.get("jepa_prediction_loss") is not None
            else None
        )
    if app_scored and app_jepa is not None:
        jepa_prediction_loss = float(app_jepa["prediction_loss"])
        jepa_anomaly_score = float(app_jepa["anomaly_score"])
        inference["graph_jepa_prediction_loss"] = inference.get("jepa_prediction_loss")
        inference["jepa_prediction_loss"] = jepa_prediction_loss
        inference["jepa_anomaly_score"] = jepa_anomaly_score
    elif graph_scored and inference.get("anomaly_score") is not None:
        jepa_anomaly_score = float(inference["anomaly_score"])
        inference["jepa_anomaly_score"] = jepa_anomaly_score

    model_identity = {
        "graph_checkpoint": inference.get("checkpoint"),
        "graph_checkpoint_epoch": inference.get("checkpoint_epoch"),
        "graph_checkpoint_sha256": inference.get("checkpoint_sha256"),
        "app_jepa_artifact": app_jepa.get("artifact") if app_jepa else None,
        "app_jepa_checkpoint": app_jepa.get("checkpoint") if app_jepa else None,
        "app_jepa_checkpoint_sha256": app_jepa.get("checkpoint_sha256") if app_jepa else None,
    }

    def _app_jepa_band() -> str:
        if not (app_scored and app_jepa is not None) or jepa_anomaly_score is None:
            return "NOMINAL"
        anomaly_val = float(jepa_anomaly_score)
        if anomaly_val >= 0.90:
            return "LOCKDOWN_ELIGIBLE"
        if anomaly_val >= 0.70:
            return "ELEVATED"
        return "NOMINAL"

    def _app_jepa_risk() -> float:
        if not (app_scored and app_jepa is not None) or jepa_anomaly_score is None:
            return 0.0
        anomaly_val = max(0.0, min(1.0, float(jepa_anomaly_score)))
        if anomaly_val < 0.70:
            return 0.0
        if anomaly_val < 0.90:
            # Map [0.70, 0.90) -> [0.45, 0.79] so TrustDegradationModel(0.45, 0.95) evaluates ELEVATED.
            ratio = (anomaly_val - 0.70) / 0.20
            return 0.45 + 0.34 * ratio
        # Map >= 0.90 into [0.95, 1.00] so RO-TDM triggers LOCKDOWN and revokes sessions.
        return min(1.0, max(0.95, anomaly_val))

    def _compute_effective_inputs() -> tuple[float, float, float]:
        base_threat = raw_threat_score if raw_threat_score is not None else 0.0
        base_assurance = raw_assurance_score if raw_assurance_score is not None else 1.0
        app_risk = _app_jepa_risk()
        app_escalated = bool(app_scored and app_risk > 0.0)

        # Force lockdown when JEPA anomaly score >= 0.90
        if app_scored and jepa_anomaly_score is not None and jepa_anomaly_score >= 0.90:
            eff_threat = 1.0
            eff_assurance = 0.0
        elif behavior_signal["active"] and app_escalated:
            eff_threat = max(base_threat, ABNORMAL_BEHAVIOR_THREAT_FLOOR, app_risk)
            eff_assurance = max(0.0, min(1.0, 1.0 - eff_threat))
        elif app_escalated:
            eff_threat = app_risk
            eff_assurance = max(0.0, min(1.0, 1.0 - eff_threat))
        elif behavior_signal["active"]:
            eff_threat = max(base_threat, ABNORMAL_BEHAVIOR_THREAT_FLOOR)
            eff_assurance = base_assurance
        elif app_jepa is None and graph_scored and raw_threat_score is not None and "checkpoint_epoch" not in inference:
            # Preserve injected unit-test fixtures that do not represent the host checkpoint.
            eff_threat = 0.0
            eff_assurance = 1.0
        else:
            eff_threat = 0.0
            eff_assurance = 1.0
        raw_risk = max(
            float(jepa_anomaly_score) if jepa_anomaly_score is not None else base_threat,
            1.0 - base_assurance,
        )
        return eff_threat, eff_assurance, raw_risk

    if status == "scored":
        try:
            risk_threshold = _threshold("SECURECREDITS_JEPA_RISK_THRESHOLD", 0.45)
            lockdown_threshold = _threshold("SECURECREDITS_JEPA_LOCKDOWN_THRESHOLD", 0.95)
            if risk_threshold > lockdown_threshold:
                raise ValueError("risk threshold must not exceed lockdown threshold")
            effective_threat_score, effective_assurance_score, raw_risk = _compute_effective_inputs()
            policy = TrustDegradationModel(
                initial_state=TrustState[current_state],
                risk_threshold=risk_threshold,
                lockdown_threshold=lockdown_threshold,
            )
            decision = policy.evaluate(
                assurance_score=effective_assurance_score,
                threat_score=effective_threat_score,
                pdp_reachable=_pdp_reachable(),
                safety_critical=False,
                cached_policy_valid=True,
            )
            if current_state == "LOCKDOWN":
                # Repeated inference cannot restore access without an explicit
                # administrator recovery approval.
                next_state = "LOCKDOWN"
                allowed = False
                explanation = f"LOCKDOWN persists pending administrator-approved recovery; {decision.reason}"
            else:
                next_state = decision.state.name
                allowed = bool(decision.allow_request)
                explanation = _governance_explanation(behavior_signal, raw_risk, decision.reason, app_jepa if app_scored else None)
            inference["governance"] = {
                "engine": "src.governance.control_plane.TrustDegradationModel",
                "state": next_state,
                "allow_request": allowed,
                "reason": explanation,
                "behavior_gate_applied": behavior_signal["active"],
                "app_jepa_alert_applied": bool(app_scored and _app_jepa_risk() > 0.0),
                "app_jepa_policy_band": _app_jepa_band(),
                "jepa_prediction_loss": jepa_prediction_loss,
                "jepa_anomaly_score": jepa_anomaly_score,
                "raw_threat_score": raw_threat_score,
                "raw_assurance_score": raw_assurance_score,
                "effective_threat_score": effective_threat_score,
                "effective_assurance_score": effective_assurance_score,
                "risk_threshold": risk_threshold,
                "lockdown_threshold": lockdown_threshold,
                "thresholds_validated": False,
                "experimental": True,
                "model_identity": model_identity,
            }
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            status = "governance_uncertainty"
            allowed = None
            next_state = current_state
            explanation = f"RO-TDM could not safely consume model output: {type(exc).__name__}: {exc}"
            inference["governance"] = {"engine": "src.governance.control_plane.TrustDegradationModel", "state": current_state, "allow_request": None, "experimental": True}
    else:
        # Fail open for availability only: preserve the existing state, do not
        # emit a score, and do not fabricate an RO-TDM decision.
        inference["governance"] = {
            "engine": "src.governance.control_plane.TrustDegradationModel",
            "state": current_state,
            "allow_request": None,
            "decision_skipped": True,
            "reason": explanation or f"No governance decision because inference status is {status}.",
            "model_identity": model_identity,
        }

    assessment_id = str(uuid.uuid4())
    timestamp = utc_now()
    recorded_checkpoint_sha = (
        app_jepa.get("checkpoint_sha256")
        if (app_scored and app_jepa and not inference.get("checkpoint_sha256"))
        else inference.get("checkpoint_sha256")
    )
    metadata = {
        "inference_status": status,
        "trigger_event_id": trigger_event_id,
        "assessment_id": assessment_id,
        "threat_score": raw_threat_score,
        "assurance_score": effective_assurance_score if status == "scored" else raw_assurance_score,
        "raw_threat_score": raw_threat_score,
        "raw_assurance_score": raw_assurance_score,
        "jepa_prediction_loss": jepa_prediction_loss,
        "jepa_anomaly_score": jepa_anomaly_score,
        "effective_threat_score": effective_threat_score,
        "effective_assurance_score": effective_assurance_score,
        "governance_state": next_state,
        "decision_allowed": allowed,
        "reason": explanation,
        "behavior_signal": behavior_signal,
        "model_identity": model_identity,
        "experimental_thresholds": status == "scored",
        "details": inference,
    }
    with closing(connect(app.state.db_path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute("SELECT security_state FROM accounts WHERE user_id=?", (account_user_id,)).fetchone()
        if not row:
            conn.rollback()
            return {"status": "invalid_input", "reason": "Account disappeared during assessment"}
        current_db_state = str(row["security_state"])
        # Serialize state transitions against concurrent requests. Recompute if
        # another request changed state while inference was running.
        if status != "scored" and current_db_state != current_state:
            next_state = current_db_state
            metadata.update(governance_state=next_state)
            inference["governance"].update(state=next_state)
        if status == "scored" and current_db_state != current_state:
            try:
                policy = TrustDegradationModel(
                    initial_state=TrustState[current_db_state],
                    risk_threshold=_threshold("SECURECREDITS_JEPA_RISK_THRESHOLD", 0.45),
                    lockdown_threshold=_threshold("SECURECREDITS_JEPA_LOCKDOWN_THRESHOLD", 0.95),
                )
                effective_threat_score, effective_assurance_score, raw_risk = _compute_effective_inputs()
                decision = policy.evaluate(
                    assurance_score=effective_assurance_score,
                    threat_score=effective_threat_score,
                    pdp_reachable=_pdp_reachable(),
                    safety_critical=False,
                    cached_policy_valid=True,
                )
                if current_db_state == "LOCKDOWN":
                    next_state = "LOCKDOWN"
                    allowed = False
                    explanation = f"LOCKDOWN persists pending administrator-approved recovery; {decision.reason}"
                else:
                    next_state = decision.state.name
                    allowed = bool(decision.allow_request)
                    explanation = _governance_explanation(behavior_signal, raw_risk, decision.reason, app_jepa if app_scored else None)
                inference["governance"].update(
                    state=next_state, allow_request=allowed, reason=explanation,
                    behavior_gate_applied=behavior_signal["active"],
                    app_jepa_alert_applied=bool(app_scored and _app_jepa_risk() > 0.0),
                    app_jepa_policy_band=_app_jepa_band(),
                    jepa_prediction_loss=jepa_prediction_loss,
                    jepa_anomaly_score=jepa_anomaly_score,
                    raw_threat_score=raw_threat_score, raw_assurance_score=raw_assurance_score,
                    effective_threat_score=effective_threat_score,
                    effective_assurance_score=effective_assurance_score,
                )
                metadata.update(
                    governance_state=next_state,
                    decision_allowed=allowed,
                    reason=explanation,
                    effective_threat_score=effective_threat_score,
                    effective_assurance_score=effective_assurance_score,
                    assurance_score=effective_assurance_score,
                )
            except Exception as exc:
                status = "governance_uncertainty"
                next_state, allowed = current_db_state, None
                explanation = f"RO-TDM state changed concurrently; decision skipped: {type(exc).__name__}: {exc}"
                metadata.update(inference_status=status, governance_state=next_state, decision_allowed=None, reason=explanation)
        metadata["details"] = inference
        conn.execute(
            """INSERT INTO jepa_assessments(
                id,timestamp,account_user_id,trigger_event_id,status,threat_score,
                assurance_score,governance_state,decision_allowed,reason,checkpoint_sha256,metadata
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (assessment_id, timestamp, account_user_id, trigger_event_id, status,
             raw_threat_score if status in {"scored", "governance_uncertainty"} else None,
             effective_assurance_score if status in {"scored", "governance_uncertainty"} else None,
             next_state, None if allowed is None else int(allowed), explanation,
             recorded_checkpoint_sha, json.dumps(metadata, sort_keys=True)),
        )

        if status == "scored":
            action_metadata = {
                "assessment_id": assessment_id,
                "trigger_event_id": trigger_event_id,
                "inference_status": status,
                "threat_score": raw_threat_score,
                "assurance_score": effective_assurance_score,
                "raw_threat_score": raw_threat_score,
                "raw_assurance_score": raw_assurance_score,
                "jepa_prediction_loss": jepa_prediction_loss,
                "jepa_anomaly_score": jepa_anomaly_score,
                "effective_threat_score": effective_threat_score,
                "effective_assurance_score": effective_assurance_score,
                "behavior_gate_applied": behavior_signal["active"],
                "app_jepa_alert_applied": bool(app_scored and _app_jepa_risk() > 0.0),
                "app_jepa_policy_band": _app_jepa_band(),
                "behavior_signal": behavior_signal,
                "model_identity": model_identity,
                "from_state": current_db_state,
                "to_state": next_state,
                "allow_request": allowed,
                "reason": explanation,
                "test_mode": False,
                "experimental_thresholds": True,
                "actor_label": "SecureCredits JEPA + RO-TDM",
            }
            conn.execute(
                "INSERT INTO security_actions(id,timestamp,actor_user_id,action_type,target_user_id,metadata) VALUES(?,?,?,?,?,?)",
                (str(uuid.uuid4()), timestamp, account_user_id, "jepa_governance_decision", account_user_id, json.dumps(action_metadata, sort_keys=True)),
            )
            if current_db_state != next_state:
                conn.execute("UPDATE accounts SET security_state=? WHERE user_id=?", (next_state, account_user_id))
                conn.execute(
                    "INSERT INTO security_state_audit(id,timestamp,actor_user_id,account_user_id,previous_state,new_state,metadata) VALUES(?,?,?,?,?,?,?)",
                    (str(uuid.uuid4()), timestamp, account_user_id, account_user_id, current_db_state, next_state, json.dumps(action_metadata, sort_keys=True)),
                )
                add_event(conn, "security_state_change", user_id=account_user_id,
                          source_account=account_user_id,
                          metadata={**action_metadata, "source": "actual_jepa_ro_tdm", "jepa_inference": True})
            if next_state == "LOCKDOWN":
                revoked_at = utc_now()
                cursor = conn.execute(
                    "UPDATE sessions SET revoked_at=? WHERE user_id=? AND revoked_at IS NULL",
                    (revoked_at, account_user_id),
                )
                count = cursor.rowcount
                revocation_meta = {
                    "revoked_session_count": count,
                    "assessment_id": assessment_id,
                    "trigger_event_id": trigger_event_id,
                    "jepa_prediction_loss": jepa_prediction_loss,
                    "jepa_anomaly_score": jepa_anomaly_score,
                    "effective_threat_score": effective_threat_score,
                    "assurance_score": effective_assurance_score,
                    "threat_score": raw_threat_score,
                    "model_identity": model_identity,
                    "reason": explanation,
                    "source": "actual_jepa_ro_tdm",
                    "test_mode": False,
                    "actor_label": "SecureCredits JEPA + RO-TDM",
                }
                conn.execute(
                    "INSERT INTO security_actions(id,timestamp,actor_user_id,action_type,target_user_id,metadata) VALUES(?,?,?,?,?,?)",
                    (str(uuid.uuid4()), revoked_at, account_user_id, "jepa_lockdown_session_revocation", account_user_id, json.dumps(revocation_meta, sort_keys=True)),
                )
                add_event(conn, "session_revocation", user_id=account_user_id,
                          source_account=account_user_id, metadata=revocation_meta)
                inference["session_revoked"] = True
                inference["revoked_session_count"] = count
            else:
                inference["session_revoked"] = False
        metadata["details"] = inference
        conn.execute("UPDATE jepa_assessments SET metadata=? WHERE id=?",
                     (json.dumps(metadata, sort_keys=True), assessment_id))
        conn.commit()
    return {"id": assessment_id, "timestamp": timestamp, "account_user_id": account_user_id,
            "trigger_event_id": trigger_event_id,
            "status": status, "threat_score": raw_threat_score,
            "assurance_score": effective_assurance_score if status == "scored" else raw_assurance_score,
            "jepa_prediction_loss": jepa_prediction_loss,
            "jepa_anomaly_score": jepa_anomaly_score,
            "effective_threat_score": effective_threat_score,
            "effective_assurance_score": effective_assurance_score,
            "model_identity": model_identity,
            "governance_state": next_state,
            "decision_allowed": allowed, "reason": explanation, "metadata": metadata}

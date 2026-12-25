"""Map audited SecureCredits events to the repository behavior-graph schema.

This adapter is intentionally explicit about domain gaps. It does not label events
as suspicious and does not turn transfer amounts into model payload bytes.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Iterable

UNKNOWN = "<UNK>"
MODEL_EVENT_TYPES = {
    "login_success",
    "login_failure",
    "session_creation",
    "session_revocation",
    "balance_view",
    "transaction_history_view",
    "credit_transfer",
    "transfer_failure",
    "unauthorized_access_attempt",
    "logout",
    "inspection_code_issued",
    "inspection_code_verified",
    "inspection_code_mismatch",
    "inspection_code_expired",
    "inspection_code_replay",
    "inspection_code_invalid",
    "unauthorized_credit_modification_attempt",
}
READ_EVENTS = {"balance_view", "transaction_history_view"}
WRITE_EVENTS = {"credit_transfer", "transfer_failure", "unauthorized_credit_modification_attempt"}


class EventMappingError(ValueError):
    """The event cannot be represented without inventing an identity or relation."""


def _parse_metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise EventMappingError("event metadata is malformed JSON") from exc
    if not isinstance(parsed, dict):
        raise EventMappingError("event metadata must be a JSON object")
    return parsed


def _model_timestamp(value: Any) -> str:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise EventMappingError("event timestamp is missing or malformed") from exc
    if parsed.tzinfo:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed.strftime("%Y-%m-%dT%H:%M:%S")


def map_events_to_behavior_rows(
    events: Iterable[dict[str, Any]], account_user_id: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return schema-valid edge rows and diagnostics for one account event window.

    Mapping contract:
    * An account-bound SecureCredits endpoint proxy is represented as a Process node.
    * demo account resources are System nodes.
    * Process --CALLS_API--> System is an existing trained relation triplet.
    * event kind is retained in action metadata, but that field is not an input
      feature in the trained encoder.
    * app read/write intent maps to the existing Read/Write permission vocabulary.
    * OS integrity is unavailable and maps to the encoder's explicit <UNK>
      bucket. Client device is not collected; its temporary schema token is
      removed from node device-count features after graph construction.
      Identity one-hot features are zeroed later exactly as in train_jepa.py.
    * payload_bytes is unavailable. The graph schema requires it, so 0 is used
      only as an absent-value placeholder; HGT ignores edge_attr entirely.
    * suspicion labels/risk are unavailable for live website events. The schema
      requires them, so neutral placeholders are retained only as separated
      labels; they are not used by the encoder, sampler, JEPA, or heads.
    """
    rows: list[dict[str, Any]] = []
    mapped_event_ids: list[str] = []
    excluded_test_event_ids: list[str] = []
    ignored_event_ids: list[str] = []
    for event in events:
        event_id = str(event.get("id") or "")
        kind = str(event.get("event_type") or "")
        metadata = _parse_metadata(event.get("metadata"))
        # Operator-injected controls and manual security-state changes are not
        # user-behavior evidence. They remain visible in the dashboard event log.
        if metadata.get("test_mode") is True:
            excluded_test_event_ids.append(event_id)
            continue
        if kind not in MODEL_EVENT_TYPES:
            ignored_event_ids.append(event_id)
            continue

        authenticated_actor_id = event.get("user_id")
        associated_account_ids = {
            str(value) for value in (event.get("source_account"), event.get("destination_account")) if value
        }
        if authenticated_actor_id:
            associated_account_ids.add(str(authenticated_actor_id))
        if not associated_account_ids:
            # Anonymous/unknown-username attempts cannot be assigned to an account.
            ignored_event_ids.append(event_id)
            continue
        if str(account_user_id) not in associated_account_ids:
            ignored_event_ids.append(event_id)
            continue

        account_targets = [str(account_user_id)]
        if kind == "credit_transfer":
            source = str(event.get("source_account") or account_user_id)
            destination = event.get("destination_account")
            account_targets = list(dict.fromkeys([source, str(destination)] if destination else [source]))
        elif event.get("source_account") and str(event["source_account"]) == str(account_user_id):
            account_targets = [str(account_user_id)]
        elif event.get("destination_account") and str(event["destination_account"]) == str(account_user_id):
            account_targets = [str(account_user_id)]

        permission = "Read" if kind in READ_EVENTS else "Write" if kind in WRITE_EVENTS else "Execute"
        timestamp = _model_timestamp(event.get("timestamp"))
        for target_account_id in account_targets:
            process_id = f"securecredits:account_endpoint:{target_account_id}"
            # Only events authenticated as this same account carry its actor ID.
            # For inbound transfers and failed logins, the account is the target,
            # while the event actor is unverified/another account.
            row_actor_id = str(authenticated_actor_id) if authenticated_actor_id and str(authenticated_actor_id) == target_account_id else UNKNOWN
            rows.append({
                "timestamp": timestamp,
                "event_category": "system_interaction",
                "source_id": process_id,
                "source_type": "Process",
                "source_subtype": "Process",
                "target_id": f"securecredits:account:{target_account_id}",
                "target_type": "System",
                "target_subtype": "System",
                "relation": "CALLS_API",
                "action": kind,
                "integrity_level": UNKNOWN,
                "permissions": permission,
                "payload_bytes": 0,
                "is_suspicious": 0,
                "risk_score": 0.0,
                "details": json.dumps({"source_event_id": event_id, "mapping": "securecredits_endpoint_to_account"}, sort_keys=True),
                "actor_id": row_actor_id,
                "user_id": str(authenticated_actor_id) if authenticated_actor_id else "unattributed",
                "device_id": UNKNOWN,
                "process_id": process_id,
                "parent_process_id": UNKNOWN,
                # This is event provenance required by the legacy schema, not an
                # identity claim used as model input (the column is scrubbed).
                "identity_type": "Human",
            })
        mapped_event_ids.append(event_id)

    return rows, {
        "mapped_event_ids": mapped_event_ids,
        "excluded_test_event_ids": excluded_test_event_ids,
        "ignored_event_ids": ignored_event_ids,
        "model_rows": len(rows),
        "feature_mapping": {
            "node_input_dim": 39,
            "relation": ["Process", "CALLS_API", "System"],
            "event_category": "system_interaction",
            "permission_mapping": "read operations=Read; transfer operations=Write; other supported API events=Execute",
            "integrity_level": "<UNK> (not collected by the web app)",
            "device_id": "not collected; unknown token removed before unique-device-count features are encoded",
            "payload_bytes": "0 schema placeholder; transfer amount is not bytes and is not substituted",
            "identity_features": "zeroed to match training preprocessing",
            "actor_ids": "only authenticated actors contribute; unauthenticated login failures do not increment unique-actor features",
            "identity_head_claim": "demo account type Human is passed as a claim to the trained head; it is not proof of identity",
            "suspicion_label_and_risk": "not available for live events; neutral schema placeholders are excluded from model inputs",
            "action_semantics": "retained in event metadata; the trained HGT encoder does not consume action or edge_attr",
            "relation_alignment": "only absent trained relation stores get empty edge_index tensors, matching the existing inference script's relation alignment",
        },
        "limitations": [
            "This is an explicit application-to-host-behavior proxy mapping, not a learned SecureCredits feature schema.",
            "Unknown login attempts without an account association are excluded from account-specific inference.",
        ],
    }

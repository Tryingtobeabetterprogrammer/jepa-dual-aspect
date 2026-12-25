"""SecureCredits-specific JEPA predictor and rolling-window features.

The repository's original Graph-JEPA checkpoint was trained on synthetic
endpoint/process graphs. This small application-domain predictor is trained on
normal SecureCredits event windows so prediction error can be interpreted in
the demo's own event vocabulary. Its output remains experimental.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable


EVENT_FEATURE_NAMES = (
    "login_success",
    "login_failure",
    "session_creation",
    "balance_view",
    "transaction_history_view",
    "credit_transfer",
    "transfer_failure",
    "transfer_held",
    "unauthorized_access_attempt",
    "logout",
    "inspection_code_issued",
    "inspection_code_verified",
    "inspection_code_mismatch",
    "inspection_code_expired",
    "inspection_code_replay",
    "unauthorized_credit_modification_attempt",
)
FEATURE_NAMES = EVENT_FEATURE_NAMES + (
    "high_value_failed_or_held_transfer",
    "total_events",
    "distinct_event_types",
)
WINDOW_MINUTES = 5
DEFAULT_ALERT_PERCENTILE = 0.90
MAX_COUNT = 20
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIVE_CHECKPOINT_REL = Path("outputs/securecredits_web_jepa/checkpoint_v1.pt")


def _timestamp(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _window_vector(events: Iterable[dict[str, Any]], balance: int) -> list[float]:
    counts = {name: 0 for name in FEATURE_NAMES}
    kinds: set[str] = set()
    high_value_floor = max(1, math.ceil(max(0, int(balance)) * 0.80))
    for event in events:
        kind = str(event.get("event_type") or "")
        if kind not in counts:
            continue
        counts[kind] += 1
        kinds.add(kind)
        if kind in {"transfer_failure", "transfer_held"}:
            try:
                amount = int(event.get("amount") or 0)
            except (TypeError, ValueError):
                amount = 0
            if amount >= high_value_floor:
                counts["high_value_failed_or_held_transfer"] += 1
    counts["total_events"] = sum(counts[name] for name in EVENT_FEATURE_NAMES)
    counts["distinct_event_types"] = len(kinds)
    scale = math.log1p(MAX_COUNT)
    return [min(1.0, math.log1p(counts[name]) / scale) for name in FEATURE_NAMES]


def event_window_pair(
    events: Iterable[dict[str, Any]],
    account_balance: int,
    *,
    now: datetime | None = None,
) -> tuple[list[float], list[float], dict[str, Any]]:
    """Build previous/current 5-minute feature vectors without future events."""
    anchor = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    current_start = anchor - timedelta(minutes=WINDOW_MINUTES)
    previous_start = anchor - timedelta(minutes=2 * WINDOW_MINUTES)
    previous: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    ignored = 0
    for event in events:
        occurred = _timestamp(event.get("timestamp"))
        if occurred is None:
            ignored += 1
        elif previous_start <= occurred < current_start:
            previous.append(event)
        elif current_start <= occurred <= anchor:
            current.append(event)
    previous.sort(key=lambda e: _timestamp(e.get("timestamp")) or anchor)
    current.sort(key=lambda e: _timestamp(e.get("timestamp")) or anchor)
    context = _window_vector(previous, account_balance)
    target = _window_vector(current, account_balance)
    return context, target, {
        "window_minutes": WINDOW_MINUTES,
        "previous_window_event_count": len(previous),
        "current_window_event_count": len(current),
        "ignored_timestamp_count": ignored,
        "current_window_counts": {
            name: int(round(math.expm1(value * math.log1p(MAX_COUNT))))
            for name, value in zip(FEATURE_NAMES, target)
        },
    }


def build_predictor(
    torch,
    input_dim: int = len(FEATURE_NAMES),
    latent_dim: int = 24,
    feature_mean=None,
    feature_std=None,
):
    """Create a small JEPA context/EMA-target/predictor module lazily."""
    from torch import nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            # Omit final LayerNorm so normal-manifold contraction does not
            # re-amplify small normal read differences or erase OOD offsets.
            self.layers = nn.Sequential(
                nn.Linear(input_dim, 48), nn.GELU(), nn.Linear(48, latent_dim)
            )

        def forward(self, x):
            return self.layers(x)

    class Predictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(latent_dim, 48), nn.GELU(), nn.Linear(48, latent_dim)
            )

        def forward(self, x):
            return self.layers(x)

    class SecureCreditsJEPA(nn.Module):
        def __init__(self):
            super().__init__()
            mean_tensor = (
                torch.zeros(input_dim, dtype=torch.float32)
                if feature_mean is None
                else torch.as_tensor(feature_mean, dtype=torch.float32).reshape(input_dim)
            )
            std_tensor = (
                torch.ones(input_dim, dtype=torch.float32)
                if feature_std is None
                else torch.as_tensor(feature_std, dtype=torch.float32).reshape(input_dim).clamp(min=1e-3)
            )
            self.register_buffer("feature_mean", mean_tensor)
            self.register_buffer("feature_std", std_tensor)
            self.context_encoder = Encoder()
            self.target_encoder = Encoder()
            self.predictor = Predictor()
            self.target_encoder.load_state_dict(self.context_encoder.state_dict())
            for parameter in self.target_encoder.parameters():
                parameter.requires_grad_(False)

        def normalize(self, x):
            return (x - self.feature_mean) / self.feature_std

        def forward(self, context, target):
            predicted = self.predictor(self.context_encoder(self.normalize(context)))
            with torch.no_grad():
                target_latent = self.target_encoder(self.normalize(target))
            per_sample = torch.nn.functional.smooth_l1_loss(
                predicted, target_latent, reduction="none"
            ).mean(dim=-1)
            return per_sample, predicted, target_latent

        @torch.no_grad()
        def update_target(self, tau: float):
            for context_parameter, target_parameter in zip(
                self.context_encoder.parameters(), self.target_encoder.parameters()
            ):
                target_parameter.mul_(tau).add_(context_parameter, alpha=1.0 - tau)

    return SecureCreditsJEPA()


def calibrated_percentile(loss: float, normal_losses: list[float]) -> float:
    """Empirical upper-tail percentile in [0,1], higher means less normal."""
    if not math.isfinite(loss) or not normal_losses:
        raise ValueError("A finite loss and non-empty normal calibration set are required")
    ordered = sorted(float(value) for value in normal_losses if math.isfinite(float(value)))
    if not ordered:
        raise ValueError("Normal calibration losses contain no finite values")
    rank = sum(value <= loss for value in ordered)
    return min(1.0, (rank + 1) / (len(ordered) + 1))


def calibrated_anomaly_score(loss: float, normal_losses: list[float]) -> float:
    """Map prediction loss to a tail-calibrated [0,1] anomaly score.

    Uniform empirical ranks force 30% of normal windows above 0.70 and 10%
    above 0.90. Anchoring [0, p99] below 0.70, (p99, pmax) across [0.70, 0.989],
    and >= pmax at [0.99, 1.00] keeps routine activity NOMINAL while letting
    progressive anomalies step smoothly through ELEVATED, DEGRADED, and LOCKDOWN.
    """
    if not math.isfinite(loss) or not normal_losses:
        raise ValueError("A finite loss and non-empty normal calibration set are required")
    ordered = sorted(float(value) for value in normal_losses if math.isfinite(float(value)))
    if not ordered:
        raise ValueError("Normal calibration losses contain no finite values")
    n = len(ordered)
    p95 = ordered[int(0.95 * (n - 1))]
    p99 = ordered[int(0.99 * (n - 1))]
    pmax = max(ordered[-1], p99 * 1.15)
    if loss <= 0.0:
        return 0.0
    if loss <= p95:
        return 0.50 * (loss / max(p95, 1e-9))
    if loss <= p99:
        return 0.50 + 0.18 * ((loss - p95) / max(p99 - p95, 1e-9))
    if loss < pmax:
        return 0.70 + 0.289 * ((loss - p99) / max(pmax - p99, 1e-9))
    excess = (loss - pmax) / max(pmax, 1e-9)
    return min(1.0, 0.99 + 0.01 * min(1.0, excess))


def score_pair(model, torch, context: list[float], target: list[float], normal_losses: list[float]):
    context_tensor = torch.tensor([context], dtype=torch.float32)
    target_tensor = torch.tensor([target], dtype=torch.float32)
    model.eval()
    with torch.inference_mode():
        losses, _, _ = model(context_tensor, target_tensor)
    loss = float(losses[0].item())
    ordered = sorted(float(value) for value in normal_losses if math.isfinite(float(value)))
    raw_percentile = calibrated_percentile(loss, ordered)
    anomaly_score = calibrated_anomaly_score(loss, ordered)
    threshold = float(DEFAULT_ALERT_PERCENTILE)
    p95_loss = ordered[int(0.95 * (len(ordered) - 1))]
    p99_loss = ordered[int(threshold * (len(ordered) - 1))]
    max_loss = max(ordered[-1], p99_loss * 1.15)
    return {
        "status": "scored",
        "prediction_loss": loss,
        "anomaly_score": anomaly_score,
        "raw_percentile": raw_percentile,
        "alert_threshold": threshold,
        "anomaly": anomaly_score >= threshold,
        "signal": "ALERT" if anomaly_score >= threshold else "NORMAL",
        "calibration_p95_loss": p95_loss,
        "calibration_p99_loss": p99_loss,
        "calibration_max_loss": max_loss,
        "model": "SecureCredits JEPA event-window predictor",
        "window_minutes": WINDOW_MINUTES,
    }


def load_live_jepa(torch, checkpoint_path: Path):
    """Strictly restore the app-domain JEPA and its held-out normal calibration."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("SecureCredits JEPA feature schema does not match this app version")
    model = build_predictor(
        torch,
        input_dim=len(FEATURE_NAMES),
        feature_mean=payload.get("feature_mean"),
        feature_std=payload.get("feature_std"),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, [float(value) for value in payload["normal_calibration_losses"]], payload


class ActualLiveJEPAService:
    """Lazy, inference-only loader for the SecureCredits app-domain JEPA predictor."""

    def __init__(self, project_root: Path = PROJECT_ROOT, checkpoint_rel: Path = LIVE_CHECKPOINT_REL):
        self.project_root = Path(project_root)
        self.checkpoint_rel = Path(checkpoint_rel)
        self._lock = threading.RLock()
        self._loaded: dict[str, Any] | None = None
        self._load_error: str | None = None

    def runtime_status(self) -> dict[str, Any]:
        checkpoint_path = self.project_root / self.checkpoint_rel
        missing = [name for name in ("torch",) if importlib.util.find_spec(name) is None]
        return {
            "configured": True,
            "checkpoint": str(self.checkpoint_rel),
            "checkpoint_present": checkpoint_path.is_file(),
            "dependencies_present": not missing,
            "missing_dependencies": missing,
            "inference_loaded": self._loaded is not None,
            "load_error": self._load_error,
            "alert_percentile_threshold": DEFAULT_ALERT_PERCENTILE,
        }

    def _load(self) -> dict[str, Any]:
        with self._lock:
            if self._loaded is not None:
                return self._loaded
            if self._load_error is not None:
                raise RuntimeError(self._load_error)
            try:
                if importlib.util.find_spec("torch") is None:
                    raise ModuleNotFoundError("Missing torch runtime for SecureCredits app-domain JEPA")
                import torch

                checkpoint_path = self.project_root / self.checkpoint_rel
                if not checkpoint_path.is_file():
                    raise FileNotFoundError(
                        f"SecureCredits app-domain JEPA checkpoint is missing: {self.checkpoint_rel}"
                    )
                model, normal_losses, payload = load_live_jepa(torch, checkpoint_path)
                self._loaded = {
                    "torch": torch,
                    "model": model,
                    "normal_losses": normal_losses,
                    "checkpoint": str(self.checkpoint_rel),
                    "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                    "artifact": str(payload.get("artifact", "SecureCredits JEPA event-window predictor")),
                    "version": int(payload.get("version", 1)),
                    "calibration_count": len(normal_losses),
                }
                return self._loaded
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise RuntimeError(self._load_error) from exc

    def score_account(
        self,
        account_user_id: str,
        events: Iterable[dict[str, Any]],
        account_balance: int = 1000,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        if not account_user_id:
            return {"status": "invalid_input", "reason": "Account user ID is required"}
        try:
            state = self._load()
        except Exception as exc:
            return {
                "status": "model_unavailable",
                "reason": str(exc),
                "checkpoint": str(self.checkpoint_rel),
            }
        try:
            filtered_events = []
            for event in events:
                meta = event.get("metadata")
                if isinstance(meta, str):
                    import json
                    try:
                        meta = json.loads(meta) if meta else {}
                    except json.JSONDecodeError:
                        meta = {}
                if isinstance(meta, dict) and meta.get("test_mode") is True:
                    continue
                filtered_events.append(event)
            context, target, window_diag = event_window_pair(
                filtered_events, account_balance, now=now
            )
            result = score_pair(
                state["model"], state["torch"], context, target, state["normal_losses"]
            )
            result.update(
                {
                    "checkpoint": state["checkpoint"],
                    "checkpoint_sha256": state["checkpoint_sha256"],
                    "artifact": state["artifact"],
                    "version": state["version"],
                    "calibration_count": state["calibration_count"],
                    "window": window_diag,
                }
            )
            return result
        except Exception as exc:
            return {
                "status": "uncertain",
                "reason": f"App-domain JEPA scoring failed: {type(exc).__name__}: {exc}",
                "checkpoint": state["checkpoint"],
                "checkpoint_sha256": state["checkpoint_sha256"],
            }

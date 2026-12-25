"""Train the demo's synthetic-normal SecureCredits JEPA event predictor.

This creates a research/demo artifact, not a production security model. It is
trained only on generated routine activity; known burst patterns are reserved
for sanity-check evaluation and never used for fitting or calibration.
"""
from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = Path(__file__).resolve().parents[1]
for path_entry in (str(WEB_DIR), str(ROOT)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

import torch
from torch.utils.data import DataLoader, TensorDataset

from app.live_jepa import (
    DEFAULT_ALERT_PERCENTILE,
    FEATURE_NAMES,
    _window_vector,
    build_predictor,
    calibrated_anomaly_score,
    calibrated_percentile,
)


def _normal_window(rng: random.Random, start: datetime) -> list[dict]:
    events: list[dict] = []
    # Cover realistic demo activity: idle windows, normal sessions, frequent UI
    # refreshes, multi-login switching, occasional single typos, inspection issuance,
    # full-balance holds, and rare single stale/accidental unauthorized hits.
    mode = rng.choices(["idle", "light", "active", "heavy"], weights=[0.16, 0.32, 0.28, 0.24])[0]
    if mode == "idle":
        if rng.random() < 0.04:
            events.append({"event_type": "login_failure"})
    else:
        logins = 1 if mode == "light" else rng.randint(1, 3) if mode == "active" else rng.randint(1, 5)
        if rng.random() < 0.12:
            events.append({"event_type": "login_failure"})
        for _ in range(logins):
            events.append({"event_type": "login_success"})
            events.append({"event_type": "session_creation"})
        reads = rng.randint(1, 5) if mode == "light" else rng.randint(4, 15) if mode == "active" else rng.randint(10, 26)
        for _ in range(reads):
            events.append({"event_type": "balance_view"})
        hreads = rng.randint(0, 5) if mode == "light" else rng.randint(3, 15) if mode == "active" else rng.randint(8, 26)
        for _ in range(hreads):
            events.append({"event_type": "transaction_history_view"})
        tx_n = rng.choices([0, 1, 2, 3, 4], weights=[0.52, 0.26, 0.13, 0.06, 0.03])[0]
        for _ in range(tx_n):
            events.append({"event_type": "credit_transfer", "amount": rng.choice([5, 10, 25, 50, 100])})
        if rng.random() < 0.10:
            events.append({"event_type": "transfer_failure", "amount": rng.choice([10, 50, 200])})
        if rng.random() < 0.12:
            events.append({"event_type": "transfer_held", "amount": 1000})
        if rng.random() < 0.28:
            issued_n = rng.choices([1, 2, 3], weights=[0.50, 0.35, 0.15])[0]
            verified_n = rng.randint(0, issued_n)
            for _ in range(issued_n):
                events.append({"event_type": "inspection_code_issued"})
            for _ in range(verified_n):
                events.append({"event_type": "inspection_code_verified"})
        if rng.random() < 0.08:
            events.append({"event_type": "inspection_code_expired"})
        if rng.random() < 0.025:
            events.append({"event_type": "unauthorized_access_attempt"})
        if rng.random() < 0.45:
            for _ in range(rng.randint(1, logins)):
                events.append({"event_type": "logout"})
    for index, event in enumerate(events):
        event["timestamp"] = (start + timedelta(seconds=10 * index)).isoformat()
    return events


def normal_pairs(count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = random.Random(seed)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    contexts, targets = [], []
    for _ in range(count):
        previous = _normal_window(rng, base)
        current = _normal_window(rng, base + timedelta(minutes=5))
        contexts.append(_window_vector(previous, 1000))
        targets.append(_window_vector(current, 1000))
    return torch.tensor(contexts, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)


def attack_cases() -> dict[str, tuple[list[float], list[float]]]:
    rng = random.Random(20261216)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    context = _window_vector(_normal_window(rng, base), 1000)
    cases: dict[str, tuple[list[float], list[float]]] = {}
    for label, event_type, amount, count in (
        ("three_failed_logins", "login_failure", None, 3),
        ("five_failed_logins", "login_failure", None, 5),
        ("three_high_value_failed_transfers", "transfer_failure", 850, 3),
        ("single_unauthorized_request", "unauthorized_access_attempt", None, 1),
        ("two_unauthorized_requests", "unauthorized_access_attempt", None, 2),
        ("three_unauthorized_requests", "unauthorized_access_attempt", None, 3),
        ("single_inspection_code_mismatch", "inspection_code_mismatch", None, 1),
        ("single_inspection_code_replay", "inspection_code_replay", None, 1),
        ("single_credit_tamper_attempt", "unauthorized_credit_modification_attempt", None, 1),
    ):
        events = [
            {"event_type": event_type, "amount": amount,
             "timestamp": (base + timedelta(minutes=5, seconds=10 * index)).isoformat()}
            for index in range(count)
        ]
        cases[label] = (context, _window_vector(events, 1000))
    browsing_tamper = [
        {"event_type": "login_success", "timestamp": (base + timedelta(minutes=5, seconds=0)).isoformat()},
        {"event_type": "session_creation", "timestamp": (base + timedelta(minutes=5, seconds=1)).isoformat()},
        {"event_type": "balance_view", "timestamp": (base + timedelta(minutes=5, seconds=2)).isoformat()},
        {"event_type": "unauthorized_credit_modification_attempt", "timestamp": (base + timedelta(minutes=5, seconds=5)).isoformat()},
    ]
    cases["credit_tamper_with_browsing"] = (context, _window_vector(browsing_tamper, 1000))
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/securecredits_web_jepa/checkpoint_v1.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    train_context, train_target = normal_pairs(15000, args.seed)
    val_context, val_target = normal_pairs(3000, args.seed + 1)
    # Standardize strictly using normal training windows; floor prevents division by zero
    # while keeping unseen out-of-distribution event dimensions sensitive without weight-decay erasure.
    feature_mean = train_context.mean(dim=0)
    feature_std = train_context.std(dim=0).clamp(min=0.03)
    model = build_predictor(torch, feature_mean=feature_mean, feature_std=feature_std)
    optimizer = torch.optim.Adam(
        list(model.context_encoder.parameters()) + list(model.predictor.parameters()),
        lr=1e-3,
    )
    loader = DataLoader(TensorDataset(train_context, train_target), batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    for _ in range(args.epochs):
        model.train()
        for context, target in loader:
            losses, _, _ = model(context, target)
            loss = losses.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.context_encoder.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), 1.0)
            optimizer.step()
            model.update_target(0.995)

    model.eval()
    with torch.inference_mode():
        val_losses, _, _ = model(val_context, val_target)
        normal_calibration = [float(value) for value in val_losses.tolist()]
        cases = {}
        for label, (context, target) in attack_cases().items():
            loss_tensor, _, _ = model(
                torch.tensor([context], dtype=torch.float32),
                torch.tensor([target], dtype=torch.float32),
            )
            loss_value = float(loss_tensor[0].item())
            anomaly_score = calibrated_anomaly_score(loss_value, normal_calibration)
            percentile = calibrated_percentile(loss_value, normal_calibration)
            cases[label] = {
                "prediction_loss": loss_value,
                "anomaly_score": anomaly_score,
                "raw_percentile": percentile,
                "alert": anomaly_score >= DEFAULT_ALERT_PERCENTILE,
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "artifact": "SecureCredits JEPA event-window predictor",
        "version": 2,
        "feature_names": list(FEATURE_NAMES),
        "feature_mean": [float(v) for v in feature_mean.tolist()],
        "feature_std": [float(v) for v in feature_std.tolist()],
        "window_minutes": 5,
        "alert_percentile_threshold": DEFAULT_ALERT_PERCENTILE,
        "training": {"normal_pairs": len(train_context), "epochs": args.epochs, "seed": args.seed,
                     "data": "generated routine SecureCredits demo activity; no live account data"},
        "calibration": {"normal_validation_pairs": len(normal_calibration),
                        "method": "tail-calibrated loss relative to p95/p99/max normal validation losses"},
        "normal_calibration_losses": normal_calibration,
        "state_dict": model.state_dict(),
        "sanity_check_attacks": cases,
    }
    torch.save(payload, args.output)
    ordered = sorted(normal_calibration)
    print(f"Saved {args.output}")
    print(f"Feature dimension: {len(FEATURE_NAMES)}")
    print(f"Normal validation loss p95: {ordered[int(0.95 * (len(ordered)-1))]:.8f}")
    print(f"Normal validation loss p99: {ordered[int(0.99 * (len(ordered)-1))]:.8f}")
    print(f"Normal validation loss max: {ordered[-1]:.8f}")
    for label, result in cases.items():
        print(f"{label}: loss={result['prediction_loss']:.8f} anomaly={result['anomaly_score']:.5f} pct={result['raw_percentile']:.5f} alert={result['alert']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

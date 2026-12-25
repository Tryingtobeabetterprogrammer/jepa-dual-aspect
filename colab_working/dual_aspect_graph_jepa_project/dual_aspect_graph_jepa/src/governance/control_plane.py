"""Privacy-aware audit and deterministic local trust degradation policy.

This is an executable research prototype. It is not a Groth16 implementation,
formal verification result, or production authorization service.
"""

from dataclasses import dataclass
from enum import IntEnum
import math
import random
import secrets
from typing import Dict, Optional


class TrustState(IntEnum):
    NOMINAL = 0
    ELEVATED = 1
    DEGRADED = 2
    ISLAND = 3
    LOCKDOWN = 4


@dataclass(frozen=True)
class TrustDecision:
    state: TrustState
    allow_request: bool
    assurance_score: float
    threat_score: float
    reason: str


class TrustDegradationModel:
    """Five-state PDP outage policy with bounded permissions while offline.

    During an outage, state can only stay the same or move toward LOCKDOWN.
    Recovery requires a reachable PDP and advances at most one state per call.
    """

    def __init__(self, initial_state: TrustState = TrustState.NOMINAL,
                 risk_threshold: float = 0.45, lockdown_threshold: float = 0.95):
        if not 0 <= risk_threshold <= lockdown_threshold <= 1:
            raise ValueError("risk thresholds must satisfy 0 <= risk <= lockdown <= 1")
        self.state = TrustState(initial_state)
        self.risk_threshold = risk_threshold
        self.lockdown_threshold = lockdown_threshold

    def evaluate(self, *, assurance_score: float, threat_score: float,
                 pdp_reachable: bool, safety_critical: bool = False,
                 cached_policy_valid: bool = True) -> TrustDecision:
        if not (math.isfinite(assurance_score) and math.isfinite(threat_score)):
            raise ValueError("scores must be finite")
        if not 0 <= assurance_score <= 1 or not 0 <= threat_score <= 1:
            raise ValueError("scores must be in [0, 1]")

        risk = max(threat_score, 1.0 - assurance_score)
        if not cached_policy_valid or risk >= self.lockdown_threshold:
            self.state = TrustState.LOCKDOWN
        elif not pdp_reachable:
            # Island mode can use a valid cached policy. Severe local risk can
            # continue degrading the node to lockdown during the outage.
            self.state = max(self.state, TrustState.ISLAND)
            if risk >= self.lockdown_threshold - 0.05:
                self.state = TrustState.LOCKDOWN
        elif risk >= self.lockdown_threshold - 0.15:
            self.state = max(self.state, TrustState.DEGRADED)
        elif risk >= self.risk_threshold:
            self.state = max(self.state, TrustState.ELEVATED)
        elif self.state > TrustState.NOMINAL:
            self.state = TrustState(self.state - 1)

        # Offline policy only permits explicit safety-critical local requests.
        if self.state == TrustState.LOCKDOWN:
            allowed = False
        elif self.state == TrustState.ISLAND:
            allowed = bool(safety_critical and cached_policy_valid)
        elif self.state == TrustState.DEGRADED:
            allowed = pdp_reachable and assurance_score >= 0.7 and threat_score < 0.5
        elif self.state == TrustState.ELEVATED:
            allowed = pdp_reachable and assurance_score >= 0.8 and threat_score < 0.35
        else:
            allowed = pdp_reachable and assurance_score >= 0.5 and threat_score < 0.7
        return TrustDecision(self.state, allowed, assurance_score, threat_score,
                             f"state={self.state.name.lower()}, risk={risk:.3f}")


class DifferentialPrivacyAuditLogger:
    """Laplace mechanism for bounded scalar audit metrics with basic composition.

    `sensitivity` must be justified for the chosen neighboring-dataset model.
    Epsilon composes linearly across emitted scalar records. This class does not
    provide a complete privacy accountant for model training or arbitrary logs.
    """

    def __init__(self, *, epsilon_budget: float = 4.0, sensitivity: float = 1.0,
                 seed: Optional[int] = None):
        if not math.isfinite(epsilon_budget) or epsilon_budget <= 0:
            raise ValueError("epsilon_budget must be finite and positive")
        if not math.isfinite(sensitivity) or sensitivity <= 0:
            raise ValueError("sensitivity must be finite and positive")
        self.epsilon_budget = float(epsilon_budget)
        self.sensitivity = float(sensitivity)
        self.epsilon_spent = 0.0
        self._rng = secrets.SystemRandom() if seed is None else random.Random(seed)

    def privatize_scalar(self, value: float, *, epsilon: float) -> Dict[str, float]:
        if not math.isfinite(value) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("value and epsilon must be finite; epsilon must be positive")
        if self.epsilon_spent + epsilon > self.epsilon_budget + 1e-12:
            raise RuntimeError("differential privacy budget exhausted")
        scale = self.sensitivity / epsilon
        noise = self._laplace(scale)
        self.epsilon_spent += epsilon
        return {"value": value + noise, "epsilon_spent": self.epsilon_spent}

    def privatize_count_vector(self, counts: Dict[str, int], *,
                               epsilon: float) -> Dict[str, object]:
        """Release a one-event/one-category count vector with Laplace noise.

        Under add/remove-one-event adjacency, the vector's L1 sensitivity is
        one. Independent Laplace noise at sensitivity/epsilon per coordinate
        therefore costs one epsilon for the vector release (not one per key).
        """
        if not counts:
            raise ValueError("counts must contain at least one category")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if any(not isinstance(v, int) or v < 0 for v in counts.values()):
            raise ValueError("count values must be non-negative integers")
        if self.epsilon_spent + epsilon > self.epsilon_budget + 1e-12:
            raise RuntimeError("differential privacy budget exhausted")
        scale = self.sensitivity / epsilon
        released = {key: max(0.0, value + self._laplace(scale))
                    for key, value in counts.items()}
        self.epsilon_spent += epsilon
        return {
            "counts": released,
            "epsilon_spent": self.epsilon_spent,
            "epsilon_for_release": epsilon,
            "noise_mechanism": "independent Laplace; L1 sensitivity=1 under add/remove one event",
        }

    def _laplace(self, scale: float) -> float:
        # Inverse CDF for Laplace(0, scale), driven by a centered uniform.
        u = self._rng.random() - 0.5
        return -scale * math.copysign(1.0, u) * math.log1p(-2.0 * abs(u))

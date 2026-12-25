"""Exhaustively check finite RO-TDM policy input classes and safety invariants.

This bounded state exploration supports the Python policy implementation. It is
not a theorem-prover proof of the complete deployed system.
"""

import argparse
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance import TrustDegradationModel, TrustState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "ro_tdm_verification.json")
    args = parser.parse_args()

    values = (0.0, 0.2, 0.44, 0.45, 0.7, 0.8, 0.94, 0.95, 1.0)
    cases = 0
    outage_cases = 0
    checked = []

    # Enumerate all states and representatives from every policy boundary class.
    for initial, assurance, threat, pdp, cached, safety in itertools.product(
        TrustState, values, values, (False, True), (False, True), (False, True)
    ):
        policy = TrustDegradationModel(initial_state=initial)
        decision = policy.evaluate(
            assurance_score=assurance,
            threat_score=threat,
            pdp_reachable=pdp,
            cached_policy_valid=cached,
            safety_critical=safety,
        )
        cases += 1
        assert isinstance(decision.state, TrustState)
        assert decision.state == policy.state
        if not pdp:
            outage_cases += 1
            assert decision.state >= initial, "trust state improved while PDP was offline"
            assert decision.state >= TrustState.ISLAND, "offline mode did not reach Island"
            if not cached:
                assert decision.state == TrustState.LOCKDOWN
            if not safety:
                assert not decision.allow_request, "routine request allowed during outage"
            # One policy evaluation is sufficient to enter ISLAND or LOCKDOWN.
            checked.append((initial.name, decision.state.name))

    # Risk degradation is monotonic when PDP connectivity and cache validity are fixed.
    risk_states = []
    for risk in values:
        policy = TrustDegradationModel()
        decision = policy.evaluate(
            assurance_score=1.0 - risk,
            threat_score=risk,
            pdp_reachable=True,
            cached_policy_valid=True,
        )
        risk_states.append(int(decision.state))
    assert risk_states == sorted(risk_states), "increasing risk improved trust state"

    report = {
        "status": "passed",
        "enumerated_cases": cases,
        "pdp_outage_cases": outage_cases,
        "risk_monotonicity_states": [TrustState(x).name for x in risk_states],
        "offline_convergence_max_evaluations": 1,
        "properties": [
            "state always remains in the five-state domain",
            "PDP outage never improves trust state",
            "PDP outage enters Island or Lockdown in one evaluation",
            "invalid cached policy forces Lockdown",
            "non-safety requests are denied while offline",
            "increasing risk does not improve state",
        ],
        "scope": "finite exhaustive exploration over enumerated state and score classes; not a theorem-prover or deployment proof",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

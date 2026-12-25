import unittest

import torch

from src.governance import (
    DifferentialPrivacyAuditLogger,
    TrustDegradationModel,
    TrustState,
)
from src.models import (
    BehavioralIdentityAssuranceEngine,
    BehavioralIdentityHead,
    BehavioralThreatHead,
)


class TestGovernancePrototype(unittest.TestCase):
    def test_island_mode_restricts_to_safety_critical_requests(self):
        policy = TrustDegradationModel()
        routine = policy.evaluate(
            assurance_score=0.95, threat_score=0.02, pdp_reachable=False
        )
        self.assertEqual(routine.state, TrustState.ISLAND)
        self.assertFalse(routine.allow_request)
        safety = policy.evaluate(
            assurance_score=0.95, threat_score=0.02, pdp_reachable=False,
            safety_critical=True,
        )
        self.assertTrue(safety.allow_request)

    def test_outage_never_improves_trust_and_recovery_is_one_step(self):
        policy = TrustDegradationModel(initial_state=TrustState.DEGRADED)
        offline = policy.evaluate(
            assurance_score=1.0, threat_score=0.0, pdp_reachable=False
        )
        self.assertGreaterEqual(offline.state, TrustState.DEGRADED)
        online = policy.evaluate(
            assurance_score=1.0, threat_score=0.0, pdp_reachable=True
        )
        self.assertEqual(online.state, TrustState.DEGRADED)

    def test_elevated_state_requires_stronger_assurance(self):
        policy = TrustDegradationModel()
        decision = policy.evaluate(
            assurance_score=0.9, threat_score=0.5, pdp_reachable=True
        )
        self.assertEqual(decision.state, TrustState.ELEVATED)
        self.assertFalse(decision.allow_request)

    def test_privacy_budget_composes_and_stops_at_limit(self):
        logger = DifferentialPrivacyAuditLogger(epsilon_budget=1.0, seed=7)
        record = logger.privatize_scalar(0.5, epsilon=0.5)
        self.assertIn("value", record)
        logger.privatize_scalar(0.5, epsilon=0.5)
        with self.assertRaises(RuntimeError):
            logger.privatize_scalar(0.5, epsilon=0.1)

    def test_private_count_vector_spends_one_epsilon_per_release(self):
        logger = DifferentialPrivacyAuditLogger(epsilon_budget=2.0, seed=3)
        result = logger.privatize_count_vector(
            {"file_access": 10, "network_connection": 4}, epsilon=1.0
        )
        self.assertEqual(result["epsilon_spent"], 1.0)
        self.assertEqual(set(result["counts"]), {"file_access", "network_connection"})
        with self.assertRaises(RuntimeError):
            logger.privatize_count_vector({"file_access": 1}, epsilon=1.1)

    def test_downstream_heads_return_expected_scores(self):
        latent = torch.zeros(2, 264)
        self.assertEqual(BehavioralThreatHead().score(latent).shape, (2,))
        identity = BehavioralIdentityHead().score(latent)
        self.assertEqual(identity.shape, (2, 3))
        self.assertTrue(torch.allclose(identity.sum(-1), torch.ones(2)))
        engine = BehavioralIdentityAssuranceEngine(
            BehavioralIdentityHead(), BehavioralThreatHead()
        )
        ias = engine(latent, torch.tensor([0, 2]))
        self.assertEqual(ias.shape, (2,))
        self.assertTrue(torch.all((ias >= 0) & (ias <= 1)))


if __name__ == "__main__":
    unittest.main(verbosity=2)

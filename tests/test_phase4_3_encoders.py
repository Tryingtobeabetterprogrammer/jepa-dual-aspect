"""
Phase 4.3 Test Suite — Context and Target Encoders with EMA Synchronization.

Tests are grouped into seven categories:

  A. Initialization       (3 tests)
  B. Gradient behaviour   (4 tests)
  C. EMA behaviour        (5 tests)
  D. EMA coverage         (3 tests)
  E. Forward pass         (4 tests)
  F. Determinism          (1 test)
  G. Device               (1 test)
  H. Tau validation fix   (1 test – regression for the <= 1.0 bug)

Total: 22 tests.

Environment: .venv_phase4 (Python 3.11.9, PyTorch 2.15.0+cpu, PyG 2.8.1)
"""

import copy
import unittest

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES
from src.models import (
    ContextTargetEncoderPair,
    CyberHeteroGraphEncoder,
    HeteroEncoderConfig,
    update_ema_target_encoder,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

CANONICAL_NTYPES: list[str] = list(CANONICAL_ENTITY_TYPES)

# 11 canonical forward directed edge triplets (from Phase 3 schema)
CANONICAL_ETYPES: list[tuple[str, str, str]] = [
    ("Process",  "executes",        "File"),
    ("Process",  "connects_to",     "Network"),
    ("Process",  "reads",           "File"),
    ("Process",  "writes",          "File"),
    ("Process",  "creates",         "Mutex"),
    ("Process",  "accesses",        "Memory"),
    ("Process",  "modifies",        "Registry"),
    ("File",     "loads",           "Process"),
    ("Process",  "has_attribute",   "Attribute"),
    ("System",   "monitors",        "Process"),
    ("Network",  "communicates_to", "Network"),
]

METADATA = (CANONICAL_NTYPES, CANONICAL_ETYPES)

INPUT_DIM  = 39
HIDDEN_DIM = 32


def _make_config(**kwargs) -> HeteroEncoderConfig:
    defaults = dict(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=2,
        num_heads=2,
        dropout=0.0,       # deterministic for tests
        use_residual=True,
        use_layer_norm=True,
        ema_tau=0.996,
    )
    defaults.update(kwargs)
    return HeteroEncoderConfig(**defaults)


def _make_hetero_data(
    num_per_type: int = 4,
    with_edges: bool = True,
    seed: int = 42,
) -> HeteroData:
    """Create a small but complete HeteroData object for testing."""
    torch.manual_seed(seed)
    data = HeteroData()
    n_map: dict[str, int] = {}
    for ntype in CANONICAL_NTYPES:
        data[ntype].x = torch.randn(num_per_type, INPUT_DIM)
        n_map[ntype] = num_per_type

    if with_edges:
        for src_t, rel, dst_t in CANONICAL_ETYPES:
            n_src = n_map[src_t]
            n_dst = n_map[dst_t]
            # Random 3 edges per relation
            src_idx = torch.randint(0, n_src, (3,))
            dst_idx = torch.randint(0, n_dst, (3,))
            data[src_t, rel, dst_t].edge_index = torch.stack([src_idx, dst_idx])
    else:
        for src_t, rel, dst_t in CANONICAL_ETYPES:
            data[src_t, rel, dst_t].edge_index = torch.empty((2, 0), dtype=torch.long)
    return data


def _make_pair(**config_kwargs) -> ContextTargetEncoderPair:
    cfg = _make_config(**config_kwargs)
    return ContextTargetEncoderPair(metadata=METADATA, config=cfg)


# ===========================================================================
# A. Initialization
# ===========================================================================

class TestAInitialization(unittest.TestCase):
    """Category A — verify structural correctness at construction time."""

    def test_A1_architecture_matches_param_names(self):
        """
        A1: Context and target encoders must have exactly the same parameter
        names and shapes after construction.
        """
        pair = _make_pair()
        ctx_params = dict(pair.context_encoder.named_parameters())
        tgt_params = dict(pair.target_encoder.named_parameters())

        self.assertEqual(
            set(ctx_params.keys()),
            set(tgt_params.keys()),
            "Context and target parameter name sets differ.",
        )
        for name in ctx_params:
            self.assertEqual(
                ctx_params[name].shape,
                tgt_params[name].shape,
                f"Shape mismatch for parameter '{name}'.",
            )

    def test_A2_target_params_equal_context_at_init(self):
        """
        A2: Every target parameter must be numerically identical to the
        corresponding context parameter immediately after construction.
        """
        pair = _make_pair()
        for (name_ctx, p_ctx), (name_tgt, p_tgt) in zip(
            pair.context_encoder.named_parameters(),
            pair.target_encoder.named_parameters(),
        ):
            self.assertEqual(name_ctx, name_tgt)
            self.assertTrue(
                torch.equal(p_ctx.data, p_tgt.data),
                f"Initial parameter mismatch for '{name_ctx}'.",
            )

    def test_A3_no_missing_or_extra_params_in_state_dict(self):
        """
        A3: The state_dict key sets of context and target must be equal;
        no parameter should be absent from either encoder.
        """
        pair = _make_pair()
        ctx_keys = set(pair.context_encoder.state_dict().keys())
        tgt_keys = set(pair.target_encoder.state_dict().keys())
        self.assertEqual(ctx_keys, tgt_keys)


# ===========================================================================
# B. Gradient behaviour
# ===========================================================================

class TestBGradients(unittest.TestCase):
    """Category B — gradient flow for context (on) and target (off)."""

    def setUp(self):
        self.pair = _make_pair()
        self.data = _make_hetero_data()

    def test_B1_context_receives_gradients(self):
        """
        B1: After a backward pass through the context encoder, at least one
        context parameter must have a non-None .grad tensor.
        """
        self.pair.context_encoder.train()
        emb = self.pair.encode_context(self.data)
        # sum all embeddings to get a scalar
        loss = sum(e.sum() for e in emb.values())
        loss.backward()
        has_grad = any(
            p.grad is not None
            for p in self.pair.context_encoder.parameters()
        )
        self.assertTrue(has_grad, "No context parameter received a gradient.")

    def test_B2_target_output_has_no_grad_fn(self):
        """
        B2: Output tensors from encode_target() must not carry a grad_fn
        (no computational graph attached).
        """
        emb = self.pair.encode_target(self.data)
        for ntype, t in emb.items():
            self.assertIsNone(
                t.grad_fn,
                f"Target output for '{ntype}' has an unexpected grad_fn.",
            )

    def test_B3_all_target_params_frozen(self):
        """
        B3: Every target encoder parameter must have requires_grad=False.
        """
        for name, param in self.pair.target_encoder.named_parameters():
            self.assertFalse(
                param.requires_grad,
                f"Target parameter '{name}' has requires_grad=True.",
            )

    def test_B4_context_params_trainable(self):
        """
        B4: Every context encoder parameter must have requires_grad=True.
        """
        for name, param in self.pair.context_encoder.named_parameters():
            self.assertTrue(
                param.requires_grad,
                f"Context parameter '{name}' has requires_grad=False.",
            )


# ===========================================================================
# C. EMA behaviour
# ===========================================================================

class TestCEMABehaviour(unittest.TestCase):
    """Category C — EMA update correctness and edge-case handling."""

    def _make_simple_pair(self, tau: float = 0.75) -> ContextTargetEncoderPair:
        return _make_pair(ema_tau=tau)

    def test_C1_exact_ema_math(self):
        """
        C1: With context param=2.0, target param=4.0, tau=0.75:
            expected = 0.75 * 4.0 + 0.25 * 2.0 = 3.5
        """
        pair = self._make_simple_pair(tau=0.75)
        # Manually set all context params to 2.0 and target to 4.0
        with torch.no_grad():
            for p in pair.context_encoder.parameters():
                p.fill_(2.0)
            for p in pair.target_encoder.parameters():
                p.fill_(4.0)

        pair.update_target_ema(tau=0.75)

        for name, p_tgt in pair.target_encoder.named_parameters():
            self.assertTrue(
                torch.allclose(p_tgt.data, torch.full_like(p_tgt.data, 3.5), atol=1e-5),
                f"EMA math wrong for param '{name}': expected 3.5, got {p_tgt.data.mean():.4f}",
            )

    def test_C2_tau_zero_target_becomes_copy_of_context(self):
        """
        C2: tau=0.0 → target becomes an exact copy of context (no momentum).
        """
        pair = _make_pair(ema_tau=0.0)
        torch.manual_seed(0)
        with torch.no_grad():
            for p in pair.context_encoder.parameters():
                nn.init.uniform_(p, -1.0, 1.0)
            for p in pair.target_encoder.parameters():
                p.fill_(99.0)  # deliberately different

        pair.update_target_ema(tau=0.0)

        for (name_ctx, p_ctx), (name_tgt, p_tgt) in zip(
            pair.context_encoder.named_parameters(),
            pair.target_encoder.named_parameters(),
        ):
            self.assertTrue(
                torch.equal(p_ctx.data, p_tgt.data),
                f"tau=0 EMA: target param '{name_ctx}' != context param.",
            )

    def test_C3_tau_near_one_target_barely_changes(self):
        """
        C3: tau=0.9999 → target param changes by < 0.01% of original range.
        """
        pair = _make_pair(ema_tau=0.9999)
        with torch.no_grad():
            for p in pair.context_encoder.parameters():
                p.fill_(0.0)   # context = 0
            for p in pair.target_encoder.parameters():
                p.fill_(1.0)   # target = 1

        pair.update_target_ema(tau=0.9999)

        for name, p_tgt in pair.target_encoder.named_parameters():
            # Expected: 0.9999 * 1.0 + 0.0001 * 0.0 = 0.9999
            self.assertTrue(
                torch.allclose(p_tgt.data, torch.full_like(p_tgt.data, 0.9999), atol=1e-5),
                f"High-tau EMA result wrong for '{name}'.",
            )

    def test_C4_invalid_tau_raises(self):
        """
        C4: tau values outside [0.0, 1.0) must raise ValueError.
        """
        pair = _make_pair()
        with self.assertRaises(ValueError, msg="tau=1.0 should raise ValueError"):
            pair.update_target_ema(tau=1.0)
        with self.assertRaises(ValueError, msg="tau=1.5 should raise ValueError"):
            pair.update_target_ema(tau=1.5)
        with self.assertRaises(ValueError, msg="tau=-0.1 should raise ValueError"):
            pair.update_target_ema(tau=-0.1)

    def test_C5_config_tau_used_when_none_passed(self):
        """
        C5: When tau=None is passed, update_target_ema uses config.ema_tau.
            Verify by checking the resulting parameter values.
        """
        cfg_tau = 0.5
        pair = _make_pair(ema_tau=cfg_tau)
        with torch.no_grad():
            for p in pair.context_encoder.parameters():
                p.fill_(2.0)
            for p in pair.target_encoder.parameters():
                p.fill_(4.0)

        pair.update_target_ema()  # tau=None → uses 0.5

        # expected: 0.5 * 4.0 + 0.5 * 2.0 = 3.0
        for name, p_tgt in pair.target_encoder.named_parameters():
            self.assertTrue(
                torch.allclose(p_tgt.data, torch.full_like(p_tgt.data, 3.0), atol=1e-5),
                f"Config-tau EMA wrong for '{name}'.",
            )


# ===========================================================================
# D. EMA coverage
# ===========================================================================

class TestDEMACoverage(unittest.TestCase):
    """
    Category D — confirm that EMA covers projector, HGT conv, and LayerNorm params.
    Done by mutating a specific parameter, running one EMA step, and verifying
    the target param changed accordingly.
    """

    def _run_coverage_check(self, group_name: str, param_key_part: str):
        """
        Helper: set all context params to 2.0 and target to 4.0.
        Run EMA with tau=0.5.  For the given parameter key substring, verify
        the target param moved to 3.0 (= 0.5 * 4 + 0.5 * 2).
        """
        pair = _make_pair(ema_tau=0.5)
        with torch.no_grad():
            for p in pair.context_encoder.parameters():
                p.fill_(2.0)
            for p in pair.target_encoder.parameters():
                p.fill_(4.0)

        pair.update_target_ema(tau=0.5)

        matched = False
        for name, p_tgt in pair.target_encoder.named_parameters():
            if param_key_part in name:
                matched = True
                self.assertTrue(
                    torch.allclose(p_tgt.data, torch.full_like(p_tgt.data, 3.0), atol=1e-5),
                    f"[{group_name}] EMA update missing for param '{name}'.",
                )
        self.assertTrue(
            matched,
            f"[{group_name}] No parameters matching '{param_key_part}' found.",
        )

    def test_D1_ema_covers_projector_params(self):
        """D1: EMA update reaches projector (Linear weight/bias)."""
        self._run_coverage_check("projector", "projector")

    def test_D2_ema_covers_hgt_conv_params(self):
        """D2: EMA update reaches HGT convolution parameters."""
        self._run_coverage_check("hgt_conv", "hgt.convs")

    def test_D3_ema_covers_layer_norm_params(self):
        """D3: EMA update reaches LayerNorm weight/bias parameters."""
        self._run_coverage_check("layer_norm", "norms")


# ===========================================================================
# E. Forward pass
# ===========================================================================

class TestEForwardPass(unittest.TestCase):
    """Category E — shape, finiteness, empty-type, and edge-configuration tests."""

    def test_E1_context_output_shapes_all_8_types(self):
        """
        E1: Context encoder output must contain all 8 canonical node types,
        each with shape [num_per_type, hidden_dim].
        """
        pair = _make_pair()
        data = _make_hetero_data(num_per_type=4)
        emb = pair.encode_context(data)
        self.assertEqual(set(emb.keys()), set(CANONICAL_NTYPES))
        for ntype, t in emb.items():
            self.assertEqual(t.shape, (4, HIDDEN_DIM), f"Shape wrong for '{ntype}'.")

    def test_E2_target_output_shapes_all_8_types(self):
        """
        E2: Target encoder output must have the same shapes as context output.
        """
        pair = _make_pair()
        data = _make_hetero_data(num_per_type=4)
        emb = pair.encode_target(data)
        self.assertEqual(set(emb.keys()), set(CANONICAL_NTYPES))
        for ntype, t in emb.items():
            self.assertEqual(t.shape, (4, HIDDEN_DIM), f"Shape wrong for '{ntype}'.")

    def test_E3_all_outputs_finite(self):
        """
        E3: Every value in every context and target output tensor must be finite.
        """
        pair = _make_pair()
        data = _make_hetero_data(num_per_type=4)
        for emb in [pair.encode_context(data), pair.encode_target(data)]:
            for ntype, t in emb.items():
                self.assertTrue(
                    torch.isfinite(t).all(),
                    f"Non-finite value in embedding for '{ntype}'.",
                )

    def test_E4_empty_edge_store_does_not_crash(self):
        """
        E4: Graphs with zero edges in every edge store must still produce valid
        [num_nodes, hidden_dim] outputs for every node type.
        """
        pair = _make_pair()
        data = _make_hetero_data(num_per_type=4, with_edges=False)
        for encode_fn in [pair.encode_context, pair.encode_target]:
            emb = encode_fn(data)
            for ntype, t in emb.items():
                self.assertEqual(t.shape[1], HIDDEN_DIM)
                self.assertTrue(torch.isfinite(t).all())


# ===========================================================================
# F. Determinism
# ===========================================================================

class TestFDeterminism(unittest.TestCase):
    """Category F — target encoder eval mode produces identical outputs on repeated calls."""

    def test_F1_target_encoder_deterministic(self):
        """
        F1: With a fixed seed and in eval mode, the target encoder must return
        identical tensors across two separate forward passes on the same data.
        """
        pair = _make_pair()
        data = _make_hetero_data(seed=7)

        torch.manual_seed(0)
        emb1 = pair.encode_target(data)
        torch.manual_seed(0)
        emb2 = pair.encode_target(data)

        for ntype in emb1:
            self.assertTrue(
                torch.equal(emb1[ntype], emb2[ntype]),
                f"Target encoder is not deterministic for '{ntype}'.",
            )


# ===========================================================================
# G. Device
# ===========================================================================

class TestGDevice(unittest.TestCase):
    """Category G — CPU execution verified without requiring CUDA."""

    def test_G1_cpu_execution(self):
        """
        G1: All tensors (inputs and outputs) must reside on CPU.
        No CUDA availability is assumed.
        """
        pair = _make_pair()
        data = _make_hetero_data()

        # Confirm pair is on CPU
        for name, param in pair.named_parameters():
            self.assertEqual(
                param.device.type,
                "cpu",
                f"Parameter '{name}' is not on CPU.",
            )

        ctx_emb = pair.encode_context(data)
        tgt_emb = pair.encode_target(data)

        for emb_dict, label in [(ctx_emb, "context"), (tgt_emb, "target")]:
            for ntype, t in emb_dict.items():
                self.assertEqual(
                    t.device.type, "cpu",
                    f"{label} embedding for '{ntype}' is not on CPU.",
                )


# ===========================================================================
# H. Tau validation regression
# ===========================================================================

class TestHTauValidationRegression(unittest.TestCase):
    """
    Category H — regression test for the Phase 4.3 tau range fix.
    Previously, encoder_config.py and hgt_encoder.py allowed tau=1.0
    (closed upper bound).  Phase 4.3 tightens this to [0.0, 1.0).
    """

    def test_H1_config_tau_1_raises(self):
        """H1: HeteroEncoderConfig with ema_tau=1.0 must raise ValueError."""
        with self.assertRaises(ValueError):
            HeteroEncoderConfig(ema_tau=1.0).validate()

    def test_H2_update_ema_standalone_tau_1_raises(self):
        """H2: update_ema_target_encoder with tau=1.0 must raise ValueError."""
        pair = _make_pair()
        with self.assertRaises(ValueError):
            update_ema_target_encoder(
                online_encoder=pair.context_encoder,
                target_encoder=pair.target_encoder,
                tau=1.0,
            )

    def test_H3_pair_update_ema_tau_1_raises(self):
        """H3: ContextTargetEncoderPair.update_target_ema(tau=1.0) must raise."""
        pair = _make_pair()
        with self.assertRaises(ValueError):
            pair.update_target_ema(tau=1.0)

    def test_H4_tau_zero_is_valid(self):
        """H4: tau=0.0 must be a valid lower bound (no exception raised)."""
        pair = _make_pair()
        try:
            pair.update_target_ema(tau=0.0)
        except ValueError:
            self.fail("update_target_ema(tau=0.0) raised ValueError unexpectedly.")

    def test_H5_reset_target_restores_equality(self):
        """
        H5: After deliberate divergence (EMA updates), reset_target_from_context
        must restore numerical equality between all context and target params.
        """
        pair = _make_pair(ema_tau=0.9)
        data = _make_hetero_data()

        # Run context forward + EMA updates to create divergence
        for _ in range(5):
            pair.encode_context(data)   # builds graph but no backward — OK for phase
            pair.update_target_ema()

        # Params should now differ
        any_different = any(
            not torch.equal(p_ctx.data, p_tgt.data)
            for p_ctx, p_tgt in zip(
                pair.context_encoder.parameters(),
                pair.target_encoder.parameters(),
            )
        )
        self.assertTrue(any_different, "Params should have diverged after EMA updates.")

        # Reset and verify equality
        pair.reset_target_from_context()
        for (name_ctx, p_ctx), (name_tgt, p_tgt) in zip(
            pair.context_encoder.named_parameters(),
            pair.target_encoder.named_parameters(),
        ):
            self.assertTrue(
                torch.equal(p_ctx.data, p_tgt.data),
                f"Param '{name_ctx}' still differs after reset_target_from_context.",
            )
        # Target must still be frozen and in eval mode after reset
        self.assertFalse(pair.target_encoder.training)
        for name, p in pair.target_encoder.named_parameters():
            self.assertFalse(p.requires_grad, f"Target param '{name}' not frozen after reset.")


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)

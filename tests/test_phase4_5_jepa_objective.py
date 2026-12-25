"""
Phase 4.5 Test Suite — JEPA Predictor, Latent Aggregation & Masked Smooth L1 Objective.

Covers categories A through G:
  A. Aggregation (canonical order, 264-dim, mean pool, presence mask, empty/missing)
  B. Predictor (shapes, hidden dims, finiteness, CPU, invalid dims, gradients)
  C. JEPA loss (Smooth L1 math, normalization, stop-grad, empty target, invalid inputs)
  D. Gradient integrity (Context + Predictor YES, Target NO, no target->predictor leak)
  E. End-to-end integration with Phase 4.4 sampler + backward pass (no training loop)
  F. Reproducibility
  G. Edge cases (tiny/sparse/single-node/reverse & non-reverse/fallback)

Environment: .venv_phase4 (Python 3.11.9, PyTorch 2.15.0+cpu, PyG 2.8.1)
"""

import unittest

import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES
from src.graph_representation.hetero_converter import HeterogeneousGraphConverter
from src.models import (
    ContextTargetEncoderPair,
    EmptyTargetPatchError,
    GraphJEPAModule,
    HeteroEncoderConfig,
    JEPAPredictor,
    JEPAPredictorConfig,
    MaskedHeteroJEPALoss,
    TypeAwareLatentAggregator,
)
from src.sampling import HeteroGraphSampler, SamplingConfig

INPUT_DIM = 39
HIDDEN_DIM = 32
LATENT_DIM = 8 * HIDDEN_DIM + 8  # 264


def _load_real_heterodata(include_reverse_edges: bool = False) -> HeteroData:
    df = pd.read_csv(
        "data/raw/cyber_behavior_events_interleaved_seed2026_n90_s30.csv"
    )
    builder = HeterogeneousBehaviorGraphBuilder()
    graph = builder.ingest_events_dataframe(df)
    bundle = HeterogeneousGraphConverter().convert(graph)
    return bundle.to_pyg_heterodata(include_reverse_edges=include_reverse_edges)


# ===========================================================================
# A. Aggregation
# ===========================================================================


class TestAAggregation(unittest.TestCase):
    def test_A1_all_8_types_fixed_dim_and_mean_pool(self):
        agg = TypeAwareLatentAggregator(hidden_dim=HIDDEN_DIM)
        self.assertEqual(agg.output_dim, LATENT_DIM)

        emb_dict = {}
        for idx, ntype in enumerate(CANONICAL_ENTITY_TYPES):
            # 2 nodes for even types, 1 node for odd types
            n = 2 if idx % 2 == 0 else 1
            t = torch.full((n, HIDDEN_DIM), float(idx + 1))
            if n == 2:
                t[1] = float(idx + 3)  # mean should be idx + 2
            emb_dict[ntype] = t

        out = agg(emb_dict)
        self.assertEqual(out.latent.shape, (LATENT_DIM,))
        self.assertEqual(out.type_embeddings.shape, (8, HIDDEN_DIM))
        self.assertEqual(out.presence_mask.shape, (8,))
        self.assertEqual(out.present_count, 8)
        self.assertTrue(torch.equal(out.presence_mask, torch.ones(8)))
        self.assertTrue(torch.isfinite(out.latent).all())

        # Verify canonical ordering and exact mean values
        for idx in range(8):
            expected_val = float(idx + 2) if idx % 2 == 0 else float(idx + 1)
            self.assertTrue(
                torch.allclose(
                    out.type_embeddings[idx],
                    torch.full((HIDDEN_DIM,), expected_val),
                )
            )

    def test_A2_empty_and_missing_node_types_safe(self):
        agg = TypeAwareLatentAggregator(hidden_dim=HIDDEN_DIM)
        emb_dict = {
            "Process": torch.ones((3, HIDDEN_DIM)),
            "File": torch.empty((0, HIDDEN_DIM)),
            # remaining 6 types missing
        }
        out = agg(emb_dict)
        self.assertEqual(out.latent.shape, (LATENT_DIM,))
        self.assertEqual(out.present_count, 1)
        self.assertEqual(float(out.presence_mask[0].item()), 1.0)
        self.assertTrue(torch.equal(out.presence_mask[1:], torch.zeros(7)))
        self.assertTrue(torch.equal(out.type_embeddings[1:], torch.zeros(7, HIDDEN_DIM)))
        self.assertTrue(torch.isfinite(out.latent).all())


# ===========================================================================
# B. Predictor
# ===========================================================================


class TestBPredictor(unittest.TestCase):
    def test_B1_shapes_configurable_hidden_dim_and_cpu(self):
        for hdim in (64, 128, 256):
            pred = JEPAPredictor(
                JEPAPredictorConfig(
                    latent_dim=LATENT_DIM,
                    hidden_dim=hdim,
                    num_layers=2,
                    dropout=0.1,
                )
            )
            x_1d = torch.randn(LATENT_DIM)
            out_1d = pred(x_1d)
            self.assertEqual(out_1d.shape, (LATENT_DIM,))
            self.assertEqual(out_1d.device.type, "cpu")
            self.assertTrue(torch.isfinite(out_1d).all())

            x_2d = torch.randn(4, LATENT_DIM)
            out_2d = pred(x_2d)
            self.assertEqual(out_2d.shape, (4, LATENT_DIM))

    def test_B2_invalid_dimensions_and_gradients(self):
        pred = JEPAPredictor()
        with self.assertRaises(ValueError):
            pred(torch.randn(100))
        with self.assertRaises(ValueError):
            pred(torch.randn(2, 3, LATENT_DIM))

        x = torch.randn(LATENT_DIM, requires_grad=True)
        out = pred(x)
        out.sum().backward()
        self.assertTrue(any(p.grad is not None for p in pred.parameters()))


# ===========================================================================
# C. JEPA Loss
# ===========================================================================


class TestCJEPALoss(unittest.TestCase):
    def test_C1_masked_smooth_l1_math_and_missing_types(self):
        criterion = MaskedHeteroJEPALoss(hidden_dim=HIDDEN_DIM, beta=1.0)

        pred = torch.zeros(LATENT_DIM, requires_grad=True)
        # Only Process (idx 0) and Network (idx 2) present in target
        tgt = torch.zeros(LATENT_DIM)
        tgt[0:HIDDEN_DIM] = 2.0
        tgt[2 * HIDDEN_DIM : 3 * HIDDEN_DIM] = 4.0
        # Put non-zero garbage in missing type slot 1 to ensure it is masked out
        tgt[HIDDEN_DIM : 2 * HIDDEN_DIM] = 999.0
        tgt[8 * HIDDEN_DIM + 0] = 1.0
        tgt[8 * HIDDEN_DIM + 2] = 1.0

        res = criterion(pred, tgt)
        self.assertTrue(res.valid)
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.valid_target_type_count, 2)
        self.assertEqual(set(res.per_type_loss.keys()), {"Process", "Network"})

        expected_0 = F.smooth_l1_loss(
            torch.zeros(HIDDEN_DIM), torch.full((HIDDEN_DIM,), 2.0), beta=1.0
        )
        expected_2 = F.smooth_l1_loss(
            torch.zeros(HIDDEN_DIM), torch.full((HIDDEN_DIM,), 4.0), beta=1.0
        )
        expected = 0.5 * (expected_0 + expected_2)
        self.assertTrue(torch.allclose(res.loss, expected))
        self.assertTrue(res.is_finite)

    def test_C2_empty_target_returns_invalid_or_raises(self):
        pred = torch.zeros(LATENT_DIM, requires_grad=True)
        tgt = torch.zeros(LATENT_DIM)  # mask is all zeros

        criterion_non_strict = MaskedHeteroJEPALoss(raise_on_empty_target=False)
        res = criterion_non_strict(pred, tgt)
        self.assertFalse(res.valid)
        self.assertIsNone(res.loss)
        self.assertEqual(res.status, "empty_target_patch")

        criterion_strict = MaskedHeteroJEPALoss(raise_on_empty_target=True)
        with self.assertRaises(EmptyTargetPatchError):
            criterion_strict(pred, tgt)

    def test_C3_invalid_shapes_and_non_finite_raise(self):
        criterion = MaskedHeteroJEPALoss()
        with self.assertRaises(ValueError):
            criterion(torch.zeros(10), torch.zeros(LATENT_DIM))
        bad = torch.zeros(LATENT_DIM)
        bad[0] = float("nan")
        with self.assertRaises(ValueError):
            criterion(bad, torch.zeros(LATENT_DIM))


# ===========================================================================
# D. Gradient Integrity & E. End-to-End Integration
# ===========================================================================


class TestDAndEGradientAndIntegration(unittest.TestCase):
    def test_D_E_end_to_end_gradient_flow_and_stop_grad(self):
        data = _load_real_heterodata(include_reverse_edges=True)
        src_x_snap = {nt: data[nt].x.clone() for nt in data.node_types}

        sample = HeteroGraphSampler(SamplingConfig(seed=42)).sample(data)
        pair = ContextTargetEncoderPair(
            metadata=data.metadata(),
            config=HeteroEncoderConfig(
                input_dim=INPUT_DIM,
                hidden_dim=HIDDEN_DIM,
                num_layers=2,
                num_heads=2,
                dropout=0.0,
            ),
        )
        jepa = GraphJEPAModule(encoder_pair=pair)

        out = jepa.forward_from_sample(sample)
        loss_res = out["loss_result"]

        self.assertTrue(loss_res.valid)
        self.assertTrue(loss_res.is_finite)
        self.assertEqual(out["context_latent"].shape, (LATENT_DIM,))
        self.assertEqual(out["target_latent"].shape, (LATENT_DIM,))
        self.assertEqual(out["predicted_latent"].shape, (LATENT_DIM,))

        # Stop-gradient verification
        self.assertIsNone(out["target_latent"].grad_fn)
        self.assertIsNotNone(out["context_latent"].grad_fn)
        self.assertIsNotNone(out["predicted_latent"].grad_fn)

        # Backward pass (no optimizer step / no training)
        jepa.zero_grad()
        loss_res.loss.backward()

        ctx_has_grad = any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in pair.context_encoder.parameters()
        )
        pred_has_grad = any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in jepa.predictor.parameters()
        )
        tgt_has_grad = any(
            p.grad is not None
            for p in pair.target_encoder.parameters()
        )

        self.assertTrue(ctx_has_grad, "Context encoder must receive gradients.")
        self.assertTrue(pred_has_grad, "Predictor must receive gradients.")
        self.assertFalse(tgt_has_grad, "Target encoder must NEVER receive gradients.")

        # Source graph must remain unmutated
        for nt, orig_x in src_x_snap.items():
            self.assertTrue(torch.equal(data[nt].x, orig_x))


# ===========================================================================
# F. Reproducibility & G. Edge Cases
# ===========================================================================


class TestFAndGReproducibilityAndEdgeCases(unittest.TestCase):
    def test_F1_deterministic_forward_with_fixed_seed(self):
        data = _load_real_heterodata(include_reverse_edges=False)
        sample = HeteroGraphSampler(SamplingConfig(seed=42)).sample(data)

        torch.manual_seed(123)
        pair1 = ContextTargetEncoderPair(
            metadata=data.metadata(),
            config=HeteroEncoderConfig(dropout=0.0),
        )
        jepa1 = GraphJEPAModule(
            pair1,
            predictor_config=JEPAPredictorConfig(dropout=0.0),
        )
        jepa1.eval()
        out1 = jepa1.forward_from_sample(sample)

        torch.manual_seed(123)
        pair2 = ContextTargetEncoderPair(
            metadata=data.metadata(),
            config=HeteroEncoderConfig(dropout=0.0),
        )
        jepa2 = GraphJEPAModule(
            pair2,
            predictor_config=JEPAPredictorConfig(dropout=0.0),
        )
        jepa2.eval()
        out2 = jepa2.forward_from_sample(sample)

        self.assertTrue(
            torch.allclose(
                out1["loss_result"].loss,
                out2["loss_result"].loss,
            )
        )

    def test_G1_single_node_and_no_edge_graphs_handled_gracefully(self):
        # Single-node graph -> sampler produces empty target -> explicit invalid loss status
        single = HeteroData()
        for nt in CANONICAL_ENTITY_TYPES:
            single[nt].x = (
                torch.randn(1, INPUT_DIM)
                if nt == "Process"
                else torch.empty((0, INPUT_DIM))
            )
        metadata = (list(CANONICAL_ENTITY_TYPES), [("Process", "SPAWNS", "Process")])
        single[("Process", "SPAWNS", "Process")].edge_index = torch.empty((2, 0), dtype=torch.long)

        sample = HeteroGraphSampler(SamplingConfig(seed=1)).sample(single)
        pair = ContextTargetEncoderPair(metadata=metadata, config=HeteroEncoderConfig(dropout=0.0))
        jepa = GraphJEPAModule(pair, raise_on_empty_target=False)
        out = jepa.forward_from_sample(sample)

        self.assertFalse(out["loss_result"].valid)
        self.assertEqual(out["loss_result"].status, "empty_target_patch")
        self.assertIsNone(out["loss_result"].loss)


if __name__ == "__main__":
    unittest.main(verbosity=2)

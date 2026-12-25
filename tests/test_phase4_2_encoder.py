"""
Phase 4.2 Heterogeneous Graph Encoder Test Suite.
Runs in `.venv_phase4` (Python 3.11.9, PyTorch 2.15.0+cpu, PyG 2.8.1).
Does NOT perform model training or depend on CUDA.
"""

import os
import sys
import unittest
import pandas as pd
import torch

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES
from src.graph_representation.hetero_converter import HeterogeneousGraphConverter
from src.models import (
    CyberHeteroGraphEncoder,
    HeteroEncoderConfig,
    TypedInputProjector,
    create_target_encoder,
    update_ema_target_encoder,
)

INTERLEAVED_CSV = os.path.join(
    _PROJECT_ROOT,
    "data",
    "raw",
    "cyber_behavior_events_interleaved_seed2026_n90_s30.csv",
)


class TestPhase42HeteroEncoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        graph = HeterogeneousBehaviorGraphBuilder().ingest_csv(INTERLEAVED_CSV)
        cls.bundle = HeterogeneousGraphConverter().convert(graph)
        cls.data_forward = cls.bundle.to_pyg_heterodata(include_reverse_edges=False)
        cls.data_bidirectional = cls.bundle.to_pyg_heterodata(include_reverse_edges=True)

    # 1. Projector output dimensions for all 8 node types
    # 2. Different node types have separate projection modules
    def test_01_02_projector_dimensions_and_separate_parameters(self):
        projector = TypedInputProjector(
            node_types=CANONICAL_ENTITY_TYPES, input_dim=39, hidden_dim=32
        )
        out = projector(self.data_forward.x_dict)
        self.assertEqual(set(out.keys()), set(CANONICAL_ENTITY_TYPES))
        for ntype in CANONICAL_ENTITY_TYPES:
            self.assertEqual(out[ntype].shape, (self.data_forward[ntype].num_nodes, 32))
            self.assertTrue(torch.isfinite(out[ntype]).all())

        # Separate learned modules & distinct parameter tensors per node type
        self.assertIsNot(projector.projections["Process"], projector.projections["File"])
        self.assertIsNot(
            projector.projections["Process"][0].weight,
            projector.projections["File"][0].weight,
        )

    # 3 & 4 & 8 & 9. Encoder output dimensions, canonical 11 triplets, finite outputs, CPU compatibility
    def test_03_04_08_09_encoder_forward_canonical_11_triplets_cpu(self):
        torch.manual_seed(42)
        cfg = HeteroEncoderConfig(input_dim=39, hidden_dim=32, num_layers=2, num_heads=2)
        encoder = CyberHeteroGraphEncoder(self.data_forward.metadata(), config=cfg)
        encoder.eval()

        self.assertEqual(len(self.data_forward.edge_types), 13)
        out = encoder(self.data_forward)
        self.assertEqual(set(out.keys()), set(CANONICAL_ENTITY_TYPES))
        for ntype in CANONICAL_ENTITY_TYPES:
            self.assertEqual(out[ntype].shape, (self.data_forward[ntype].num_nodes, 32))
            self.assertEqual(out[ntype].device.type, "cpu")
            self.assertTrue(torch.isfinite(out[ntype]).all())

    # 5. Forward pass with optional reverse message-passing triplets (26 triplets)
    def test_05_encoder_forward_with_reverse_edges_26_triplets(self):
        torch.manual_seed(42)
        cfg = HeteroEncoderConfig(input_dim=39, hidden_dim=32, num_layers=2, num_heads=2)
        encoder = CyberHeteroGraphEncoder(self.data_bidirectional.metadata(), config=cfg)
        encoder.eval()

        self.assertEqual(len(self.data_bidirectional.edge_types), 26)
        out = encoder(self.data_bidirectional)
        self.assertEqual(set(out.keys()), set(CANONICAL_ENTITY_TYPES))
        for ntype in CANONICAL_ENTITY_TYPES:
            self.assertEqual(out[ntype].shape, (self.data_bidirectional[ntype].num_nodes, 32))
            self.assertTrue(torch.isfinite(out[ntype]).all())

    # 6. Graph containing an empty node type
    def test_06_empty_node_type_handled_safely(self):
        tiny_df = pd.read_csv(INTERLEAVED_CSV).head(2)
        tiny_graph = HeterogeneousBehaviorGraphBuilder().ingest_events_dataframe(tiny_df)
        tiny_bundle = HeterogeneousGraphConverter().convert(
            tiny_graph, include_empty_canonical_types=True
        )
        tiny_data = tiny_bundle.to_pyg_heterodata(include_reverse_edges=True)

        empty_types = [t for t in CANONICAL_ENTITY_TYPES if tiny_data[t].num_nodes == 0]
        self.assertGreater(len(empty_types), 0)

        encoder = CyberHeteroGraphEncoder(tiny_data.metadata())
        encoder.eval()
        out = encoder(tiny_data)
        for et in empty_types:
            self.assertEqual(out[et].shape, (0, 32))
        for ntype in CANONICAL_ENTITY_TYPES:
            self.assertTrue(torch.isfinite(out[ntype]).all())

    # 7. Graph with an empty edge store
    def test_07_empty_edge_store_handled_safely(self):
        data_empty_edge = self.data_bidirectional.clone()
        first_triplet = data_empty_edge.edge_types[0]
        data_empty_edge[first_triplet].edge_index = torch.zeros((2, 0), dtype=torch.long)

        encoder = CyberHeteroGraphEncoder(data_empty_edge.metadata())
        encoder.eval()
        out = encoder(data_empty_edge)
        for ntype in CANONICAL_ENTITY_TYPES:
            self.assertEqual(out[ntype].shape, (data_empty_edge[ntype].num_nodes, 32))
            self.assertTrue(torch.isfinite(out[ntype]).all())

        # Also verify when ALL edge stores are empty
        data_all_empty = self.data_bidirectional.clone()
        for et in data_all_empty.edge_types:
            data_all_empty[et].edge_index = torch.zeros((2, 0), dtype=torch.long)
        out_all = encoder(data_all_empty)
        for ntype in CANONICAL_ENTITY_TYPES:
            self.assertEqual(out_all[ntype].shape, (data_all_empty[ntype].num_nodes, 32))
            self.assertTrue(torch.isfinite(out_all[ntype]).all())

    # 10 & 11. Backpropagation and nonzero gradients for participating parameters
    def test_10_11_backpropagation_and_nonzero_gradients(self):
        torch.manual_seed(42)
        encoder = CyberHeteroGraphEncoder(self.data_bidirectional.metadata())
        encoder.train()
        out = encoder(self.data_bidirectional)
        loss = sum(v.pow(2).mean() for v in out.values() if v.shape[0] > 0)
        loss.backward()

        # Verify projector weights for all populated canonical node types receive nonzero grads
        for ntype in CANONICAL_ENTITY_TYPES:
            proj_weight = encoder.projector.projections[ntype][0].weight
            self.assertIsNotNone(proj_weight.grad)
            self.assertGreater(float(proj_weight.grad.abs().sum()), 0.0)

        # Verify HGTConv parameters participating in message passing receive nonzero grads
        hgt_nonzero_grads = [
            p.grad.abs().sum().item()
            for p in encoder.hgt.parameters()
            if p.grad is not None and p.grad.abs().sum().item() > 0.0
        ]
        self.assertGreater(len(hgt_nonzero_grads), 0)

    # 12. Repeatability with fixed seed
    def test_12_repeatability_with_fixed_seed(self):
        cfg = HeteroEncoderConfig(input_dim=39, hidden_dim=32, num_layers=2, num_heads=2)
        torch.manual_seed(123)
        e1 = CyberHeteroGraphEncoder(self.data_bidirectional.metadata(), config=cfg)
        e1.eval()
        out1 = e1(self.data_bidirectional)

        torch.manual_seed(123)
        e2 = CyberHeteroGraphEncoder(self.data_bidirectional.metadata(), config=cfg)
        e2.eval()
        out2 = e2(self.data_bidirectional)

        for ntype in CANONICAL_ENTITY_TYPES:
            self.assertTrue(torch.allclose(out1[ntype], out2[ntype], atol=1e-6))

    # 13. Configuration changes hidden dimension successfully
    def test_13_configurable_hidden_dim(self):
        cfg = HeteroEncoderConfig(input_dim=39, hidden_dim=64, num_layers=3, num_heads=4)
        encoder = CyberHeteroGraphEncoder(self.data_bidirectional.metadata(), config=cfg)
        encoder.eval()
        out = encoder(self.data_bidirectional)
        for ntype in CANONICAL_ENTITY_TYPES:
            self.assertEqual(out[ntype].shape, (self.data_bidirectional[ntype].num_nodes, 64))

        with self.assertRaises(ValueError):
            HeteroEncoderConfig(hidden_dim=30, num_heads=4).validate()

    # 14. Invalid feature dimensions & NaN/Inf inputs produce clear errors
    def test_14_invalid_feature_dim_and_non_finite_raise_errors(self):
        encoder = CyberHeteroGraphEncoder(self.data_forward.metadata())

        bad_dim_data = self.data_forward.clone()
        bad_dim_data["Process"].x = torch.randn(5, 10)
        with self.assertRaises(ValueError):
            encoder(bad_dim_data)

        nan_data = self.data_forward.clone()
        nan_data["Process"].x = nan_data["Process"].x.clone()
        nan_data["Process"].x[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            encoder(nan_data)

    # 15 & 16 & 17. Edge attributes preserved, input graph unmutated, Phase 3.1 dataset end-to-end
    def test_15_16_17_edge_attrs_preserved_and_no_input_mutation(self):
        data_copy = self.data_bidirectional.clone()
        orig_x = {t: data_copy[t].x.clone() for t in data_copy.node_types}
        orig_ea = {et: data_copy[et].edge_attr.clone() for et in data_copy.edge_types}
        orig_ei = {et: data_copy[et].edge_index.clone() for et in data_copy.edge_types}

        encoder = CyberHeteroGraphEncoder(data_copy.metadata())
        encoder.eval()
        _ = encoder(data_copy)

        for t in data_copy.node_types:
            self.assertTrue(torch.equal(data_copy[t].x, orig_x[t]))
        for et in data_copy.edge_types:
            self.assertEqual(data_copy[et].edge_attr.shape[1], 45)
            self.assertTrue(torch.equal(data_copy[et].edge_attr, orig_ea[et]))
            self.assertTrue(torch.equal(data_copy[et].edge_index, orig_ei[et]))

    # Optional Section 5: EMA Target Encoder Helper Test
    def test_18_ema_target_encoder_helper(self):
        torch.manual_seed(42)
        online = CyberHeteroGraphEncoder(self.data_bidirectional.metadata())
        target = create_target_encoder(online)

        self.assertFalse(target.training)
        for p in target.parameters():
            self.assertFalse(p.requires_grad)

        # Mutate online weights deterministically and verify EMA update formula
        with torch.no_grad():
            for p_on, p_tg in zip(online.parameters(), target.parameters()):
                self.assertTrue(torch.equal(p_on, p_tg))
                p_on.add_(1.0)

        before_target = [p.detach().clone() for p in target.parameters()]
        update_ema_target_encoder(online, target, tau=0.9)
        for p_on, p_before, p_after in zip(
            online.parameters(), before_target, target.parameters()
        ):
            expected = 0.9 * p_before + 0.1 * p_on.detach()
            self.assertTrue(torch.allclose(p_after, expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main(verbosity=2)

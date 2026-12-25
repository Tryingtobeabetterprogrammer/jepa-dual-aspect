"""
Phase 4.4 Test Suite — Heterogeneous Graph Sampling & Leakage-Safe Patch Selection.

Covers categories A through H:
  A. Basic functionality
  B. Leakage prevention (node, edge, feature, label, reverse-edge, alignment)
  C. Graph integrity & non-mutation
  D. Sparse and small graph edge cases
  E. Reproducibility & global RNG isolation
  F. Configuration validation
  G. Metadata verification
  H. Integration with Phase 4.2/4.3 ContextTargetEncoderPair

Environment: .venv_phase4 (Python 3.11.9, PyTorch 2.15.0+cpu, PyG 2.8.1)
"""

import copy
import random
import unittest

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES
from src.graph_representation.hetero_converter import HeterogeneousGraphConverter
from src.models import ContextTargetEncoderPair, HeteroEncoderConfig
from src.sampling import (
    HeteroGraphSampler,
    InsufficientGraphError,
    SamplingConfig,
    validate_sampling_result,
)

INPUT_DIM = 39
EDGE_DIM = 45
HIDDEN_DIM = 32


def _load_real_heterodata(include_reverse_edges: bool = False) -> HeteroData:
    df = pd.read_csv(
        "data/raw/cyber_behavior_events_interleaved_seed2026_n90_s30.csv"
    )
    builder = HeterogeneousBehaviorGraphBuilder()
    graph = builder.ingest_events_dataframe(df)
    bundle = HeterogeneousGraphConverter().convert(graph)
    return bundle.to_pyg_heterodata(include_reverse_edges=include_reverse_edges)


def _make_synthetic_heterodata(
    counts_by_type: dict[str, int],
    edges: list[tuple[tuple[str, str, str], int, int]] | None = None,
    seed: int = 123,
    include_reverse: bool = False,
) -> HeteroData:
    torch.manual_seed(seed)
    data = HeteroData()
    for ntype, cnt in counts_by_type.items():
        data[ntype].x = torch.randn(cnt, INPUT_DIM)
        data[ntype].y = torch.randint(0, 2, (cnt,))
        data[ntype].node_ids = [f"{ntype}:node_{i}" for i in range(cnt)]
        data[ntype].num_nodes = cnt

    grouped: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
    if edges:
        for etype, u, v in edges:
            grouped.setdefault(etype, []).append((u, v))

    for etype, pairs in grouped.items():
        src_list = [p[0] for p in pairs]
        dst_list = [p[1] for p in pairs]
        data[etype].edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        data[etype].edge_attr = torch.randn(len(pairs), EDGE_DIM)
        data[etype].y = torch.randint(0, 2, (len(pairs),))

        if include_reverse:
            src_t, rel, dst_t = etype
            rev_etype = (dst_t, f"rev_{rel}", src_t)
            data[rev_etype].edge_index = torch.tensor([dst_list, src_list], dtype=torch.long)
            data[rev_etype].edge_attr = data[etype].edge_attr.clone()
            data[rev_etype].is_reverse_edge = True

    return data


# ===========================================================================
# A. Basic functionality
# ===========================================================================


class TestABasicFunctionality(unittest.TestCase):
    def test_A1_sampling_succeeds_on_real_graph(self):
        data = _load_real_heterodata(include_reverse_edges=False)
        sampler = HeteroGraphSampler(SamplingConfig(seed=42))
        result = sampler.sample(data)

        self.assertEqual(result.status, "success")
        self.assertTrue(result.leakage_check_passed)
        self.assertIsInstance(result.context_data, HeteroData)
        self.assertIsInstance(result.target_data, HeteroData)
        self.assertEqual(set(result.context_data.node_types), set(CANONICAL_ENTITY_TYPES))
        self.assertEqual(set(result.target_data.node_types), set(CANONICAL_ENTITY_TYPES))

    def test_A2_dimensions_preserved_for_all_8_types_and_edges(self):
        data = _load_real_heterodata(include_reverse_edges=False)
        sampler = HeteroGraphSampler(SamplingConfig(seed=7))
        result = sampler.sample(data)

        for view in (result.context_data, result.target_data):
            for ntype in CANONICAL_ENTITY_TYPES:
                self.assertEqual(view[ntype].x.shape[1], INPUT_DIM)
            for etype in data.edge_types:
                self.assertIn(etype, view.edge_types)
                self.assertEqual(view[etype].edge_attr.shape[1], EDGE_DIM)


# ===========================================================================
# B. Leakage prevention
# ===========================================================================


class TestBLeakagePrevention(unittest.TestCase):
    def test_B1_disjoint_node_sets_by_default(self):
        data = _load_real_heterodata()
        result = HeteroGraphSampler(SamplingConfig(seed=42)).sample(data)
        for ntype in data.node_types:
            ctx_ids = set(result.context_node_ids[ntype])
            tgt_ids = set(result.target_node_ids[ntype])
            self.assertEqual(ctx_ids.intersection(tgt_ids), set())

    def test_B2_no_target_features_or_labels_in_context(self):
        # Give target-candidate nodes distinct recognizable feature values?
        # Even better: verify every node row in context_data[ntype].x matches
        # ONLY the corresponding context node_id in source_data, and no 'y' exists.
        data = _load_real_heterodata()
        result = HeteroGraphSampler(SamplingConfig(seed=99)).sample(data)

        for ntype in data.node_types:
            self.assertFalse(hasattr(result.context_data[ntype], "y"))
            self.assertFalse(hasattr(result.target_data[ntype], "y"))
            src_id_to_idx = {nid: i for i, nid in enumerate(data[ntype].node_ids)}
            for local_i, nid in enumerate(result.context_node_ids[ntype]):
                self.assertNotIn(nid, set(result.target_node_ids[ntype]))
                src_i = src_id_to_idx[nid]
                self.assertTrue(
                    torch.equal(result.context_data[ntype].x[local_i], data[ntype].x[src_i])
                )

    def test_B3_no_cross_boundary_or_target_edges_in_context(self):
        data = _load_real_heterodata()
        result = HeteroGraphSampler(SamplingConfig(seed=42)).sample(data)

        for etype in result.context_data.edge_types:
            src_t, _, dst_t = etype
            ei = result.context_data[etype].edge_index
            ctx_src_ids = result.context_node_ids[src_t]
            ctx_dst_ids = result.context_node_ids[dst_t]
            tgt_src_set = set(result.target_node_ids[src_t])
            tgt_dst_set = set(result.target_node_ids[dst_t])
            for u, v in zip(ei[0].tolist(), ei[1].tolist()):
                self.assertNotIn(ctx_src_ids[u], tgt_src_set)
                self.assertNotIn(ctx_dst_ids[v], tgt_dst_set)

    def test_B4_reverse_edges_do_not_bypass_isolation(self):
        data = _load_real_heterodata(include_reverse_edges=True)
        result = HeteroGraphSampler(SamplingConfig(seed=42)).sample(data)
        summary = validate_sampling_result(data, result)
        self.assertTrue(summary["valid"])
        self.assertTrue(summary["disjoint"])

        rev_types = [et for et in data.edge_types if et[1].startswith("rev_")]
        self.assertGreater(len(rev_types), 0)
        for etype in rev_types:
            self.assertTrue(bool(result.context_data[etype].is_reverse_edge))
            self.assertTrue(bool(result.target_data[etype].is_reverse_edge))

    def test_B5_edge_attributes_stay_aligned_with_filtered_edges(self):
        # Construct deterministic distinct edge_attr rows so alignment can be verified 1:1
        counts = {"Process": 4, "File": 4}
        edges = [
            (("Process", "READS_FILE", "File"), 0, 0),
            (("Process", "READS_FILE", "File"), 1, 1),
            (("Process", "READS_FILE", "File"), 2, 2),
            (("Process", "READS_FILE", "File"), 3, 3),
        ]
        data = _make_synthetic_heterodata(counts, edges, seed=10)
        # Encode exact endpoint indices in first two dims of edge_attr
        ea = torch.zeros((4, EDGE_DIM), dtype=torch.float32)
        for i in range(4):
            ea[i, 0] = float(i)
            ea[i, 1] = float(i * 10)
        data[("Process", "READS_FILE", "File")].edge_attr = ea

        result = HeteroGraphSampler(
            SamplingConfig(strategy="random_node", seed=5)
        ).sample(data)

        for view, nids_map in (
            (result.context_data, result.context_node_ids),
            (result.target_data, result.target_node_ids),
        ):
            etype = ("Process", "READS_FILE", "File")
            ei = view[etype].edge_index
            view_ea = view[etype].edge_attr
            self.assertEqual(ei.shape[1], view_ea.shape[0])
            for k in range(ei.shape[1]):
                p_id = nids_map["Process"][int(ei[0, k])]
                f_id = nids_map["File"][int(ei[1, k])]
                orig_idx = int(p_id.split("_")[-1])
                self.assertEqual(p_id.split("_")[-1], f_id.split("_")[-1])
                self.assertEqual(float(view_ea[k, 0]), float(orig_idx))
                self.assertEqual(float(view_ea[k, 1]), float(orig_idx * 10))

    def test_B6_shared_anchor_policy_explicit_and_disabled_by_default(self):
        cfg_default = SamplingConfig()
        self.assertFalse(cfg_default.allow_shared_anchors)
        self.assertEqual(cfg_default.max_shared_anchors, 0)

        data = _load_real_heterodata()
        cfg_shared = SamplingConfig(
            allow_shared_anchors=True,
            max_shared_anchors=2,
            seed=42,
        )
        result = HeteroGraphSampler(cfg_shared).sample(data)
        total_shared = sum(len(v) for v in result.shared_anchor_ids.values())
        self.assertGreater(total_shared, 0)
        self.assertLessEqual(total_shared, 2)
        self.assertTrue(validate_sampling_result(data, result)["valid"])


# ===========================================================================
# C. Graph integrity
# ===========================================================================


class TestCGraphIntegrity(unittest.TestCase):
    def test_C1_source_graph_not_mutated(self):
        data = _load_real_heterodata(include_reverse_edges=True)
        x_snap = {nt: data[nt].x.clone() for nt in data.node_types}
        ei_snap = {et: data[et].edge_index.clone() for et in data.edge_types}

        _ = HeteroGraphSampler(SamplingConfig(seed=11)).sample(data)

        for nt, orig_x in x_snap.items():
            self.assertTrue(torch.equal(data[nt].x, orig_x))
        for et, orig_ei in ei_snap.items():
            self.assertTrue(torch.equal(data[et].edge_index, orig_ei))

    def test_C2_local_indexing_bounds_and_finiteness(self):
        data = _load_real_heterodata(include_reverse_edges=True)
        for strategy in ("connectivity_bfs", "stratified_random", "random_node"):
            result = HeteroGraphSampler(
                SamplingConfig(strategy=strategy, seed=21)
            ).sample(data)
            summary = validate_sampling_result(data, result)
            self.assertTrue(summary["valid"])


# ===========================================================================
# D. Sparse and small graph cases
# ===========================================================================


class TestDSparseAndSmallGraphs(unittest.TestCase):
    def test_D1_empty_graph(self):
        data = _make_synthetic_heterodata({"Process": 0, "File": 0})
        result = HeteroGraphSampler(SamplingConfig()).sample(data)
        self.assertEqual(result.status, "empty_graph")
        self.assertFalse(result.satisfied_constraints)
        self.assertTrue(result.leakage_check_passed)

    def test_D2_single_node_graph(self):
        data = _make_synthetic_heterodata({"Process": 1})
        result = HeteroGraphSampler(SamplingConfig()).sample(data)
        self.assertEqual(result.status, "partial_small_graph")
        self.assertFalse(result.satisfied_constraints)
        self.assertEqual(sum(result.context_node_counts.values()), 1)
        self.assertEqual(sum(result.target_node_counts.values()), 0)

    def test_D3_single_node_strict_raises(self):
        data = _make_synthetic_heterodata({"Process": 1})
        sampler = HeteroGraphSampler(SamplingConfig(strict_min_nodes=True))
        with self.assertRaises(InsufficientGraphError):
            sampler.sample(data)

    def test_D4_missing_node_types_and_single_node_type(self):
        # Only 2 of 8 node types present, one with 1 node
        data = _make_synthetic_heterodata(
            {"Process": 3, "System": 1},
            edges=[(("Process", "CALLS_API", "System"), 0, 0)],
        )
        result = HeteroGraphSampler(SamplingConfig(seed=3)).sample(data)
        self.assertEqual(result.status, "success")
        self.assertTrue(result.leakage_check_passed)

    def test_D5_no_edges_and_empty_edge_stores(self):
        data = _make_synthetic_heterodata({"Process": 4, "File": 3})
        data[("Process", "READS_FILE", "File")].edge_index = torch.empty((2, 0), dtype=torch.long)
        data[("Process", "READS_FILE", "File")].edge_attr = torch.empty((0, EDGE_DIM), dtype=torch.float32)

        result = HeteroGraphSampler(SamplingConfig(seed=4)).sample(data)
        self.assertEqual(result.status, "success")
        self.assertEqual(sum(result.context_edge_counts.values()), 0)
        self.assertEqual(sum(result.target_edge_counts.values()), 0)
        self.assertTrue(any("zero edges" in w.lower() for w in result.warnings))

    def test_D6_disconnected_components(self):
        # Two disconnected components: (P0->F0) and (P1->F1)
        data = _make_synthetic_heterodata(
            {"Process": 2, "File": 2},
            edges=[
                (("Process", "READS_FILE", "File"), 0, 0),
                (("Process", "READS_FILE", "File"), 1, 1),
            ],
        )
        result = HeteroGraphSampler(SamplingConfig(seed=12)).sample(data)
        self.assertEqual(result.status, "success")
        self.assertTrue(result.leakage_check_passed)


# ===========================================================================
# E. Reproducibility
# ===========================================================================


class TestEReproducibility(unittest.TestCase):
    def test_E1_same_seed_produces_identical_views(self):
        data = _load_real_heterodata()
        r1 = HeteroGraphSampler(SamplingConfig(seed=101)).sample(data)
        r2 = HeteroGraphSampler(SamplingConfig(seed=101)).sample(data)

        self.assertEqual(r1.context_node_ids, r2.context_node_ids)
        self.assertEqual(r1.target_node_ids, r2.target_node_ids)
        for nt in data.node_types:
            self.assertTrue(torch.equal(r1.context_data[nt].x, r2.context_data[nt].x))
            self.assertTrue(torch.equal(r1.target_data[nt].x, r2.target_data[nt].x))

    def test_E2_different_seeds_can_produce_different_samples(self):
        data = _load_real_heterodata()
        r1 = HeteroGraphSampler(SamplingConfig(seed=1)).sample(data)
        r2 = HeteroGraphSampler(SamplingConfig(seed=999)).sample(data)
        self.assertNotEqual(
            (r1.context_node_ids, r1.target_node_ids),
            (r2.context_node_ids, r2.target_node_ids),
        )

    def test_E3_does_not_mutate_global_rng(self):
        data = _load_real_heterodata()
        random.seed(777)
        np.random.seed(777)
        torch.manual_seed(777)

        _ = HeteroGraphSampler(SamplingConfig(seed=42)).sample(data)

        py_val = random.random()
        np_val = float(np.random.rand())
        th_val = float(torch.rand(1).item())

        random.seed(777)
        np.random.seed(777)
        torch.manual_seed(777)

        self.assertEqual(py_val, random.random())
        self.assertEqual(np_val, float(np.random.rand()))
        self.assertEqual(th_val, float(torch.rand(1).item()))


# ===========================================================================
# F. Configuration validation
# ===========================================================================


class TestFConfigValidation(unittest.TestCase):
    def test_F1_invalid_ratios_and_counts_raise(self):
        bad_configs = [
            dict(context_ratio=0.0),
            dict(context_ratio=1.0),
            dict(target_ratio=-0.1),
            dict(context_ratio=0.7, target_ratio=0.5),  # > 1.0 disjoint
            dict(min_context_nodes=-1),
            dict(min_target_nodes=-2),
            dict(min_context_nodes=0, min_target_nodes=0),
            dict(min_context_nodes=5, max_context_nodes=3),
            dict(strategy="unknown_strategy"),
            dict(allow_shared_anchors=False, max_shared_anchors=2),
            dict(allow_shared_anchors=True, max_shared_anchors=0),
        ]
        for kwargs in bad_configs:
            with self.assertRaises(ValueError, msg=f"Should fail for {kwargs}"):
                SamplingConfig(**kwargs).validate()


# ===========================================================================
# G. Metadata verification
# ===========================================================================


class TestGMetadataVerification(unittest.TestCase):
    def test_G1_metadata_matches_actual_view_tensors(self):
        data = _load_real_heterodata()
        result = HeteroGraphSampler(SamplingConfig(seed=42)).sample(data)

        for ntype in data.node_types:
            self.assertEqual(
                result.context_node_counts[ntype],
                result.context_data[ntype].x.shape[0],
            )
            self.assertEqual(
                result.target_node_counts[ntype],
                result.target_data[ntype].x.shape[0],
            )
            self.assertEqual(
                len(result.context_node_ids[ntype]),
                result.context_node_counts[ntype],
            )
            self.assertEqual(
                len(result.target_node_ids[ntype]),
                result.target_node_counts[ntype],
            )

        for etype in data.edge_types:
            self.assertEqual(
                result.context_edge_counts[etype],
                result.context_data[etype].edge_index.shape[1],
            )
            self.assertEqual(
                result.target_edge_counts[etype],
                result.target_data[etype].edge_index.shape[1],
            )


# ===========================================================================
# H. Integration with ContextTargetEncoderPair (Phase 4.2 / 4.3)
# ===========================================================================


class TestHEncoderIntegration(unittest.TestCase):
    def test_H1_sampled_views_forward_through_context_and_target_encoders(self):
        for include_rev in (False, True):
            data = _load_real_heterodata(include_reverse_edges=include_rev)
            result = HeteroGraphSampler(SamplingConfig(seed=42)).sample(data)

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

            ctx_emb = pair.encode_context(result.context_data)
            tgt_emb = pair.encode_target(result.target_data)

            self.assertEqual(set(ctx_emb.keys()), set(CANONICAL_ENTITY_TYPES))
            self.assertEqual(set(tgt_emb.keys()), set(CANONICAL_ENTITY_TYPES))

            for ntype in CANONICAL_ENTITY_TYPES:
                self.assertEqual(
                    ctx_emb[ntype].shape,
                    (result.context_node_counts[ntype], HIDDEN_DIM),
                )
                self.assertEqual(
                    tgt_emb[ntype].shape,
                    (result.target_node_counts[ntype], HIDDEN_DIM),
                )
                self.assertTrue(torch.isfinite(ctx_emb[ntype]).all())
                self.assertTrue(torch.isfinite(tgt_emb[ntype]).all())
                self.assertIsNone(tgt_emb[ntype].grad_fn)


if __name__ == "__main__":
    unittest.main(verbosity=2)

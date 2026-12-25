"""
Validation Test Suite for Phase 3: Feature Engineering, Heterogeneous Conversion,
Label-Leakage Prevention, Metadata Preservation, and Temporal Snapshot Dataset.
"""

import os
import sys
import unittest
import numpy as np

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.graph_ingestion.simulator import CyberBehaviorSimulator
from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES, CONFIRMED_RELATIONS
from src.graph_representation.dataset import BehaviorGraphDataset
from src.graph_representation.hetero_converter import (
    HeterogeneousGraphConverter,
    is_pyg_available,
)
from src.graph_representation.validator import validate_hetero_bundle


class TestPhase3GraphRepresentation(unittest.TestCase):
    def setUp(self):
        self.sim = CyberBehaviorSimulator(seed=42)
        self.df = self.sim.generate_events(num_normal=60, num_suspicious=25)
        self.builder = HeterogeneousBehaviorGraphBuilder()
        self.graph = self.builder.ingest_events_dataframe(self.df)
        self.converter = HeterogeneousGraphConverter()
        self.bundle = self.converter.convert(self.graph)

    def test_01_canonical_node_types_and_dimensions(self):
        summary = validate_hetero_bundle(self.bundle)
        self.assertTrue(summary["valid"])
        self.assertEqual(set(self.bundle.node_types), set(CANONICAL_ENTITY_TYPES))
        expected_dim = self.bundle.feature_metadata["node_feature_dim"]
        for ntype in self.bundle.node_types:
            x = self.bundle.x_dict[ntype]
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual(x.shape[1], expected_dim)
            self.assertGreater(x.shape[0], 0)

    def test_02_relation_triplets_and_edge_index_bounds(self):
        self.assertGreater(len(self.bundle.edge_types), 0)
        observed_rels = {rel for _, rel, _ in self.bundle.edge_types}
        self.assertEqual(observed_rels, set(CONFIRMED_RELATIONS))

        for triplet in self.bundle.edge_types:
            src_type, _, dst_type = triplet
            ei = self.bundle.edge_index_dict[triplet]
            self.assertEqual(ei.dtype, np.int64)
            self.assertEqual(ei.shape[0], 2)
            self.assertGreaterEqual(ei.min(), 0)
            self.assertLess(ei[0].max(), len(self.bundle.idx_to_node_id[src_type]))
            self.assertLess(ei[1].max(), len(self.bundle.idx_to_node_id[dst_type]))

    def test_03_no_nan_or_inf_in_features(self):
        for ntype, x in self.bundle.x_dict.items():
            self.assertFalse(np.isnan(x).any(), f"NaN in {ntype}")
            self.assertFalse(np.isinf(x).any(), f"Inf in {ntype}")
        for triplet, ea in self.bundle.edge_attr_dict.items():
            self.assertFalse(np.isnan(ea).any(), f"NaN in {triplet}")
            self.assertFalse(np.isinf(ea).any(), f"Inf in {triplet}")

    def test_04_strict_label_separation_prevents_leakage(self):
        # Flip all is_suspicious and risk_score labels in a copied DataFrame
        flipped_df = self.df.copy()
        flipped_df["is_suspicious"] = 1 - flipped_df["is_suspicious"]
        flipped_df["risk_score"] = 0.99

        flipped_graph = HeterogeneousBehaviorGraphBuilder().ingest_events_dataframe(flipped_df)
        flipped_bundle = self.converter.convert(flipped_graph)

        # Input features x_dict and edge_attr_dict MUST remain 100% identical
        for ntype in self.bundle.node_types:
            np.testing.assert_array_equal(self.bundle.x_dict[ntype], flipped_bundle.x_dict[ntype])
        for triplet in self.bundle.edge_types:
            np.testing.assert_array_equal(
                self.bundle.edge_attr_dict[triplet],
                flipped_bundle.edge_attr_dict[triplet],
            )
            # While labels must differ!
            self.assertFalse(
                np.array_equal(
                    self.bundle.edge_labels_dict[triplet]["is_suspicious"],
                    flipped_bundle.edge_labels_dict[triplet]["is_suspicious"],
                )
            )

    def test_05_metadata_and_id_mappings_preserved(self):
        total_meta_edges = 0
        for ntype in self.bundle.node_types:
            for idx, nid in enumerate(self.bundle.idx_to_node_id[ntype]):
                self.assertEqual(self.bundle.node_id_maps[ntype][nid], idx)
                self.assertEqual(self.bundle.node_metadata_dict[ntype][idx]["node_id"], nid)

        for triplet in self.bundle.edge_types:
            for rec in self.bundle.edge_metadata_dict[triplet]:
                self.assertIn("permissions", rec)
                self.assertIn("integrity_level", rec)
                self.assertIn("actor_id", rec)
                self.assertIn("user_id", rec)
                self.assertIn("device_id", rec)
                self.assertIn("identity_type", rec)
                self.assertIn("timestamp", rec)
                total_meta_edges += 1

        self.assertEqual(total_meta_edges, len(self.df))

    def test_06_deterministic_conversion(self):
        bundle_again = self.converter.convert(self.graph)
        self.assertEqual(self.bundle.node_types, bundle_again.node_types)
        self.assertEqual(self.bundle.edge_types, bundle_again.edge_types)
        for ntype in self.bundle.node_types:
            np.testing.assert_array_equal(self.bundle.x_dict[ntype], bundle_again.x_dict[ntype])
        for triplet in self.bundle.edge_types:
            np.testing.assert_array_equal(
                self.bundle.edge_index_dict[triplet],
                bundle_again.edge_index_dict[triplet],
            )
            np.testing.assert_array_equal(
                self.bundle.edge_attr_dict[triplet],
                bundle_again.edge_attr_dict[triplet],
            )

    def test_07_unknown_categorical_values_handled_safely(self):
        mod_df = self.df.copy()
        mod_df.loc[0, "permissions"] = "UnseenCustomPermission"
        mod_df.loc[0, "integrity_level"] = "UnseenLevel"
        mod_graph = HeterogeneousBehaviorGraphBuilder().ingest_events_dataframe(mod_df)
        mod_bundle = self.converter.convert(mod_graph)
        summary = validate_hetero_bundle(mod_bundle)
        self.assertTrue(summary["valid"])

    def test_08_dataset_prevents_invalid_single_graph_split(self):
        # Build a 1-sample dataset directly in memory
        single_ds = BehaviorGraphDataset.from_temporal_windows(self.df, window_seconds=999999)
        self.assertEqual(len(single_ds), 1)
        self.assertFalse(single_ds.has_independent_splits)
        with self.assertRaises(ValueError):
            single_ds.chronological_split()

        # Smaller windows yield >= 3 chronological snapshots that split without shuffling
        win_ds = BehaviorGraphDataset.from_temporal_windows(self.df, window_seconds=180)
        self.assertGreaterEqual(len(win_ds), 3)
        train_ds, val_ds, test_ds = win_ds.chronological_split()
        self.assertEqual(len(train_ds) + len(val_ds) + len(test_ds), len(win_ds))
        self.assertLessEqual(train_ds[-1].window_end, val_ds[0].window_start)
        self.assertLessEqual(val_ds[-1].window_end, test_ds[0].window_start)

    def test_09_pyg_adapter_behavior_matches_environment(self):
        if is_pyg_available():
            hetero_data = self.bundle.to_pyg_heterodata()
            self.assertEqual(set(hetero_data.node_types), set(self.bundle.node_types))
        else:
            with self.assertRaises(RuntimeError):
                self.bundle.to_pyg_heterodata()


if __name__ == "__main__":
    unittest.main(verbosity=2)

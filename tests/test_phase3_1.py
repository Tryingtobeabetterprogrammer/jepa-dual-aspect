"""
Phase 3.1 Hardening & Correction Test Suite:
- Task 1: Validator failure tests (dtypes, ID maps, metadata alignment, bounds, NaN/Inf, structural leakage)
- Task 2: FeatureEncoder hardening (invalid max_log_payload, null/NaN/negative/Inf/non-numeric payload, <UNK>)
- Task 3: BehaviorGraphDataset.from_single_csv() (valid, missing cols, invalid timestamps, empty CSV, determinism)
- Task 4: Interleaved simulator reproducibility, backward compatibility, and non-segregated timeline
- Task 5: Optional model-level reverse edges for Phase 4 HGTConv
"""

import copy
import os
import sys
import tempfile
import unittest
import warnings
import networkx as nx
import numpy as np
import pandas as pd

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.graph_ingestion.simulator import CyberBehaviorSimulator
from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_representation.dataset import BehaviorGraphDataset
from src.graph_representation.feature_encoder import BehaviorFeatureEncoder
from src.graph_representation.hetero_converter import HeterogeneousGraphConverter
from src.graph_representation.reverse_edges import (
    build_reverse_message_passing_edges,
    validate_reverse_edge_bundle,
)
from src.graph_representation.validator import validate_hetero_bundle


class TestPhase31Hardening(unittest.TestCase):
    def setUp(self):
        self.sim = CyberBehaviorSimulator(seed=2026)
        self.df = self.sim.generate_events(num_normal=60, num_suspicious=25, interleave=True)
        self.graph = HeterogeneousBehaviorGraphBuilder().ingest_events_dataframe(self.df)
        self.converter = HeterogeneousGraphConverter()
        self.bundle = self.converter.convert(self.graph)

    # ------------------------------------------------------------------
    # Task 1: Validator Failure Tests
    # ------------------------------------------------------------------
    def test_validator_rejects_wrong_dtypes(self):
        b1 = copy.deepcopy(self.bundle)
        b1.x_dict["Process"] = b1.x_dict["Process"].astype(np.float64)
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b1)

        b2 = copy.deepcopy(self.bundle)
        t = b2.edge_types[0]
        b2.edge_attr_dict[t] = b2.edge_attr_dict[t].astype(np.float64)
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b2)

        b3 = copy.deepcopy(self.bundle)
        b3.edge_index_dict[t] = b3.edge_index_dict[t].astype(np.int32)
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b3)

    def test_validator_rejects_broken_id_maps_and_node_metadata(self):
        b1 = copy.deepcopy(self.bundle)
        first_nid = b1.idx_to_node_id["Process"][0]
        b1.node_id_maps["Process"][first_nid] = 999
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b1)

        b2 = copy.deepcopy(self.bundle)
        b2.node_metadata_dict["Process"][0]["node_id"] = "wrong:id"
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b2)

    def test_validator_rejects_misaligned_edge_metadata_and_labels(self):
        t = self.bundle.edge_types[0]
        b1 = copy.deepcopy(self.bundle)
        b1.edge_metadata_dict[t][0]["source_id"] = "wrong:source"
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b1)

        b2 = copy.deepcopy(self.bundle)
        b2.edge_labels_dict[t]["is_suspicious"][0] = 1 - int(b2.edge_labels_dict[t]["is_suspicious"][0])
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b2)

    def test_validator_rejects_bad_dims_oob_indices_nan_inf_and_leakage(self):
        t = self.bundle.edge_types[0]

        b_dim = copy.deepcopy(self.bundle)
        b_dim.x_dict["Process"] = b_dim.x_dict["Process"][:, :-1]
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b_dim)

        b_oob = copy.deepcopy(self.bundle)
        b_oob.edge_index_dict[t][0, 0] = 9999
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b_oob)

        b_nan = copy.deepcopy(self.bundle)
        b_nan.x_dict["Process"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b_nan)

        b_inf = copy.deepcopy(self.bundle)
        b_inf.edge_attr_dict[t][0, 0] = np.inf
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b_inf)

        # Structural label leakage test: inject risk_score into a triplet with >2 distinct values
        b_leak = copy.deepcopy(self.bundle)
        risk_triplet = next(
            tr for tr in b_leak.edge_types
            if len(b_leak.edge_labels_dict[tr]["risk_score"]) >= 3
            and np.unique(b_leak.edge_labels_dict[tr]["risk_score"]).size > 2
        )
        b_leak.edge_attr_dict[risk_triplet][:, 0] = (
            b_leak.edge_labels_dict[risk_triplet]["risk_score"].astype(np.float32)
        )
        with self.assertRaises(ValueError):
            validate_hetero_bundle(b_leak)

    # ------------------------------------------------------------------
    # Task 2: FeatureEncoder Hardening Tests
    # ------------------------------------------------------------------
    def test_feature_encoder_rejects_invalid_max_log_payload(self):
        for bad in (0.0, -5.0, float("nan"), float("inf"), True, "16"):
            with self.assertRaises(ValueError):
                BehaviorFeatureEncoder(max_log_payload=bad)

    def test_feature_encoder_handles_invalid_payloads_and_null_categories(self):
        enc = BehaviorFeatureEncoder(strict_numeric=False)
        base_rec = {
            "event_category": None,
            "relation": "SPAWNS",
            "integrity_level": float("nan"),
            "permissions": "",
            "identity_type": "Human",
            "timestamp": "2026-11-24 09:00:00",
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = enc.encode_edge_features(
                [
                    {**base_rec},  # missing payload_bytes
                    {**base_rec, "payload_bytes": None},
                    {**base_rec, "payload_bytes": float("nan")},
                    {**base_rec, "payload_bytes": -42},
                ]
            )
        self.assertEqual(out.shape, (4, len(enc.edge_feature_names)))
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(enc.sanitized_payload_count, 4)
        self.assertEqual(len(caught), 4)

        # Inf and non-numeric strings always raise ValueError
        for bad_val in (float("inf"), "not_a_number", True):
            with self.assertRaises(ValueError):
                enc.encode_edge_features([{**base_rec, "payload_bytes": bad_val}])

        # strict_numeric=True rejects missing/NaN/negative payloads
        strict_enc = BehaviorFeatureEncoder(strict_numeric=True)
        for bad_val in (None, float("nan"), -1):
            with self.assertRaises(ValueError):
                strict_enc.encode_edge_features([{**base_rec, "payload_bytes": bad_val}])

        # Zero-edge graph must not divide by zero
        g_zero = nx.MultiDiGraph()
        g_zero.add_node("proc:a:1", node_type="Process", entity_subtype="Process")
        node_out = enc.encode_node_features(g_zero, ["proc:a:1"])
        self.assertEqual(node_out.shape, (1, len(enc.node_feature_names)))
        self.assertTrue(np.isfinite(node_out).all())

    # ------------------------------------------------------------------
    # Task 3: BehaviorGraphDataset.from_single_csv() Tests
    # ------------------------------------------------------------------
    def test_from_single_csv_valid_deterministic_and_error_cases(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            valid_csv = os.path.join(tmpdir, "valid.csv")
            self.df.to_csv(valid_csv, index=False)

            ds1 = BehaviorGraphDataset.from_single_csv(valid_csv)
            ds2 = BehaviorGraphDataset.from_single_csv(valid_csv)
            self.assertEqual(len(ds1), 1)
            self.assertFalse(ds1.has_independent_splits)
            self.assertEqual(ds1[0].bundle.graph_metadata["total_edges"], len(self.df))
            self.assertEqual(
                ds1[0].bundle.graph_metadata["total_nodes"],
                self.graph.number_of_nodes(),
            )
            np.testing.assert_array_equal(
                ds1[0].bundle.x_dict["Process"],
                ds2[0].bundle.x_dict["Process"],
            )

            # Missing column
            missing_col_csv = os.path.join(tmpdir, "missing_col.csv")
            self.df.drop(columns=["actor_id"]).to_csv(missing_col_csv, index=False)
            with self.assertRaises(ValueError):
                BehaviorGraphDataset.from_single_csv(missing_col_csv)

            # Invalid timestamp
            bad_ts_csv = os.path.join(tmpdir, "bad_ts.csv")
            bad_df = self.df.copy()
            bad_df.loc[0, "timestamp"] = "not-a-valid-timestamp"
            bad_df.to_csv(bad_ts_csv, index=False)
            with self.assertRaises(ValueError):
                BehaviorGraphDataset.from_single_csv(bad_ts_csv)

            # Header-only empty CSV
            empty_rows_csv = os.path.join(tmpdir, "empty_rows.csv")
            self.df.iloc[0:0].to_csv(empty_rows_csv, index=False)
            with self.assertRaises(ValueError):
                BehaviorGraphDataset.from_single_csv(empty_rows_csv)

            # 0-byte empty CSV
            zero_byte_csv = os.path.join(tmpdir, "zero.csv")
            with open(zero_byte_csv, "w", encoding="utf-8"):
                pass
            with self.assertRaises(ValueError):
                BehaviorGraphDataset.from_single_csv(zero_byte_csv)

    # ------------------------------------------------------------------
    # Task 4: Interleaved Simulator Tests
    # ------------------------------------------------------------------
    def test_interleaved_simulator_reproducible_and_distributed_across_windows(self):
        df_a = CyberBehaviorSimulator(seed=2026).generate_events(90, 30, interleave=True)
        df_b = CyberBehaviorSimulator(seed=2026).generate_events(90, 30, interleave=True)
        pd.testing.assert_frame_equal(df_a, df_b)

        ds = BehaviorGraphDataset.from_temporal_windows(df_a, window_seconds=180)
        self.assertGreaterEqual(len(ds), 3)
        train_ds, val_ds, test_ds = ds.chronological_split()

        def count_classes(split_ds):
            normal, susp = 0, 0
            for s in split_ds:
                for t in s.bundle.edge_types:
                    y = s.bundle.edge_labels_dict[t]["is_suspicious"]
                    susp += int((y == 1).sum())
                    normal += int((y == 0).sum())
            return normal, susp

        for split_ds in (train_ds, val_ds, test_ds):
            n_norm, n_susp = count_classes(split_ds)
            self.assertGreater(n_norm, 0)
            self.assertGreater(n_susp, 0)

    # ------------------------------------------------------------------
    # Task 5: Reverse-Edge Transformation Tests
    # ------------------------------------------------------------------
    def test_reverse_message_passing_edges_preserves_canonical_and_traceability(self):
        rev_bundle = build_reverse_message_passing_edges(self.bundle)
        rev_summary = validate_reverse_edge_bundle(rev_bundle)
        self.assertTrue(rev_summary["valid"])
        self.assertEqual(rev_summary["total_reverse_edges"], len(self.df))

        # Base bundle must remain untouched (11 forward triplets, canonical names only)
        self.assertEqual(len(self.bundle.edge_types), 13)
        for _, rel, _ in self.bundle.edge_types:
            self.assertFalse(rel.startswith("rev_"))

        # HGT metadata exposes both forward and reverse triplets
        node_types, all_edge_types = rev_bundle.get_hgt_metadata()
        self.assertEqual(len(node_types), 8)
        self.assertEqual(len(all_edge_types), 26)


if __name__ == "__main__":
    unittest.main(verbosity=2)

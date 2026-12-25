"""
Phase 4.6B Test Suite — Scalable Dataset Expansion, Run-Level Splitting & Audit.

Environment: .venv_phase4 (Python 3.11.9)
"""

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.data_pipeline import (
    DatasetAuditor,
    DatasetExpansionConfig,
    RunSplitManager,
    ScalableBehaviorGenerator,
)
from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES, CONFIRMED_RELATIONS
from src.graph_representation.dataset import BehaviorGraphDataset
from src.graph_representation.reverse_edges import build_reverse_message_passing_edges
from src.models import (
    ContextTargetEncoderPair,
    GraphJEPAModule,
    HeteroEncoderConfig,
    JEPAPredictorConfig,
)
from src.training import GraphJEPATrainer, TrainingConfig


class TestPhase46BDatasetExpansion(unittest.TestCase):
    def test_01_invalid_configurations_raise(self):
        with self.assertRaises(ValueError):
            DatasetExpansionConfig.from_preset("unknown_scale")
        with self.assertRaises(ValueError):
            DatasetExpansionConfig(num_runs=2).validate()
        with self.assertRaises(ValueError):
            DatasetExpansionConfig(train_ratio=0.7, val_ratio=0.3).validate()
        with self.assertRaises(ValueError):
            DatasetExpansionConfig(events_per_run_min=200, events_per_run_max=100).validate()
        with self.assertRaises(ValueError):
            DatasetExpansionConfig(suspicious_ratio_min=0.5, suspicious_ratio_max=0.2).validate()
        with self.assertRaises(ValueError):
            DatasetExpansionConfig(window_seconds=0).validate()

    def test_02_reproducibility_and_independent_run_seeds(self):
        cfg = DatasetExpansionConfig.from_preset("small", base_seed=2026)
        runs_a = ScalableBehaviorGenerator(cfg).generate_all_runs()
        runs_b = ScalableBehaviorGenerator(cfg).generate_all_runs()

        self.assertEqual(len(runs_a), 6)
        seeds = [r.run_seed for r in runs_a]
        self.assertEqual(len(set(seeds)), 6, "Each run must have an independent seed.")

        for ra, rb in zip(runs_a, runs_b):
            self.assertEqual(ra.run_id, rb.run_id)
            self.assertTrue(ra.events_df.equals(rb.events_df))

    def test_03_scales_split_independence_and_no_temporal_leakage(self):
        for scale_name in ("small", "medium"):
            cfg = DatasetExpansionConfig.from_preset(scale_name, base_seed=2026)
            runs = ScalableBehaviorGenerator(cfg).generate_all_runs()
            split_res = RunSplitManager(cfg).split_runs(runs)
            report = DatasetAuditor.audit(split_res)

            self.assertTrue(report["leakage_free"], f"Leakage detected for {scale_name}")
            self.assertEqual(report["entity_id_overlap_across_splits"], {"train_val": 0, "train_test": 0, "val_test": 0})
            self.assertEqual(report["run_overlap_across_splits"], {"train_val": 0, "train_test": 0, "val_test": 0})
            self.assertEqual(report["temporal_overlap_count"], 0)
            self.assertEqual(report["schema_error_count"], 0)
            self.assertEqual(report["non_finite_tensor_count"], 0)
            self.assertGreater(report["total_events"], 400)

    def test_04_schema_preservation_save_reload_and_audit_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = DatasetExpansionConfig.from_preset(
                "small", output_dir=tmpdir, overwrite=True
            )
            runs = ScalableBehaviorGenerator(cfg).generate_all_runs()
            splitter = RunSplitManager(cfg)
            split_res = splitter.split_runs(runs)
            out_dir = splitter.save_splits(split_res)

            report = DatasetAuditor.audit(split_res)
            json_path, md_path = DatasetAuditor.save_reports(report, out_dir)
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())
            loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded_json["total_events"], report["total_events"])

            # Load a saved CSV via Phase 3 BehaviorGraphDataset
            train_csvs = list((out_dir / "train").glob("*.csv"))
            self.assertGreaterEqual(len(train_csvs), 1)
            ds = BehaviorGraphDataset.from_single_csv(str(train_csvs[0]))
            self.assertEqual(len(ds), 1)
            bundle = ds[0].bundle
            self.assertEqual(set(bundle.node_types), set(CANONICAL_ENTITY_TYPES))
            for etype in bundle.edge_types:
                self.assertIn(etype[1], CONFIRMED_RELATIONS)

    def test_05_duplicate_detection(self):
        cfg = DatasetExpansionConfig.from_preset("small", base_seed=99)
        runs = ScalableBehaviorGenerator(cfg).generate_all_runs()
        # Inject an exact duplicate row in run 0
        dup_row = runs[0].events_df.iloc[[0]].copy()
        runs[0].events_df = pd.concat([runs[0].events_df, dup_row], ignore_index=True)
        split_res = RunSplitManager(cfg).split_runs(runs)
        report = DatasetAuditor.audit(split_res)
        self.assertGreaterEqual(report["duplicate_event_rows"], 1)

    def test_06_training_pipeline_compatibility_smoke(self):
        cfg = DatasetExpansionConfig.from_preset("small", base_seed=2026)
        runs = ScalableBehaviorGenerator(cfg).generate_all_runs()
        split_res = RunSplitManager(cfg).split_runs(runs)

        train_graphs = [
            build_reverse_message_passing_edges(s.bundle).to_pyg_heterodata()
            for s in split_res.datasets_by_split["train"].samples[:2]
        ]
        val_graphs = [
            build_reverse_message_passing_edges(s.bundle).to_pyg_heterodata()
            for s in split_res.datasets_by_split["val"].samples[:1]
        ]

        pair = ContextTargetEncoderPair(
            metadata=train_graphs[0].metadata(),
            config=HeteroEncoderConfig(dropout=0.0),
        )
        jepa = GraphJEPAModule(
            pair,
            predictor_config=JEPAPredictorConfig(hidden_dim=64, dropout=0.0),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = GraphJEPATrainer(
                jepa,
                TrainingConfig(
                    epochs=1,
                    samples_per_epoch=2,
                    device="cpu",
                    checkpoint_dir=tmpdir,
                    save_every_epochs=0,
                ),
            )
            hist = trainer.fit(train_graphs, val_graphs=val_graphs)
            self.assertEqual(len(hist), 1)
            self.assertIsNotNone(hist[0].train_loss)


if __name__ == "__main__":
    unittest.main(verbosity=2)

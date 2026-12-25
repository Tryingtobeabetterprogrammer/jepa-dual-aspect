"""
Validation Test Suite for Phase 2: Behavior Simulator & Heterogeneous Graph Ingestion.
Uses standard library unittest so it runs reliably without requiring external test runners.
"""

import os
import sys
import tempfile
import unittest
import pandas as pd

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.graph_ingestion.config import Phase2Config
from src.graph_ingestion.simulator import CyberBehaviorSimulator
from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_ingestion.visualizer import BehaviorGraphVisualizer
from src.graph_ingestion.schema import (
    CANONICAL_ENTITY_TYPES,
    CONFIRMED_RELATIONS,
    EXPECTED_RELATION_COUNT,
    REQUIRED_COLUMNS,
    REQUIRED_EVENT_CATEGORIES,
    VALID_IDENTITY_TYPES,
    normalize_entity_type,
    validate_events_dataframe,
    validate_graph,
)


class TestPhase2BehaviorGraph(unittest.TestCase):
    def setUp(self):
        self.sim = CyberBehaviorSimulator(seed=42)
        self.df = self.sim.generate_events(num_normal=60, num_suspicious=25)
        self.builder = HeterogeneousBehaviorGraphBuilder()
        self.graph = self.builder.ingest_events_dataframe(self.df)

    def test_01_all_8_canonical_entity_types_supported_and_present(self):
        self.assertEqual(len(CANONICAL_ENTITY_TYPES), 8)
        observed_node_types = {d["node_type"] for _, d in self.graph.nodes(data=True)}
        self.assertEqual(observed_node_types, set(CANONICAL_ENTITY_TYPES))

        # Verify subtype -> canonical normalization
        self.assertEqual(normalize_entity_type("NetworkEndpoint"), ("Network", "NetworkEndpoint"))
        self.assertEqual(normalize_entity_type("RegistryKey"), ("Registry", "RegistryKey"))
        self.assertEqual(normalize_entity_type("MemoryRegion"), ("Memory", "MemoryRegion"))
        self.assertEqual(normalize_entity_type("SystemAPI"), ("System", "SystemAPI"))
        self.assertEqual(normalize_entity_type("PrivilegeAttribute"), ("Attribute", "PrivilegeAttribute"))

    def test_02_all_12_relations_supported_and_validated(self):
        self.assertEqual(len(CONFIRMED_RELATIONS), 12)
        self.assertEqual(EXPECTED_RELATION_COUNT, 12)
        observed_relations = {d["relation"] for _, _, d in self.graph.edges(data=True)}
        self.assertEqual(observed_relations, set(CONFIRMED_RELATIONS))

    def test_03_all_7_required_event_categories_generated(self):
        observed_categories = set(self.df["event_category"])
        self.assertEqual(observed_categories, set(REQUIRED_EVENT_CATEGORIES))

    def test_04_attribution_metadata_present_and_preserved(self):
        attribution_cols = ("actor_id", "user_id", "device_id", "process_id", "parent_process_id", "identity_type")
        for col in attribution_cols:
            self.assertIn(col, self.df.columns)
            self.assertFalse(self.df[col].isnull().any())

        self.assertTrue(set(self.df["identity_type"]).issubset(VALID_IDENTITY_TYPES))
        self.assertEqual(set(self.df["identity_type"]), {"Human", "Machine", "Hybrid"})

        # Verify preserved on graph edges
        for _, _, edge_data in self.graph.edges(data=True):
            for col in attribution_cols:
                self.assertIn(col, edge_data)
                self.assertNotEqual(str(edge_data[col]).strip(), "")

    def test_05_permissions_and_integrity_preserved_per_edge(self):
        # Verify proc:scada_client.exe:3412 has multiple distinct permissions across its edges
        scada_edges = [
            d for u, _, d in self.graph.edges(data=True)
            if u == "proc:scada_client.exe:3412"
        ]
        self.assertGreater(len(scada_edges), 1)
        distinct_perms = {d["permissions"] for d in scada_edges}
        distinct_integrity = {d["integrity_level"] for d in scada_edges}
        self.assertGreater(len(distinct_perms), 1, "Expected multiple distinct per-edge permissions")
        self.assertIn("Medium", distinct_integrity)
        self.assertIn("High", distinct_integrity)

        # Node also tracks all observed permissions rather than only the first
        node_perms = set(self.graph.nodes["proc:scada_client.exe:3412"]["observed_permissions"])
        self.assertEqual(node_perms, distinct_perms)

    def test_06_required_columns_and_no_missing_values(self):
        for col in REQUIRED_COLUMNS:
            self.assertIn(col, self.df.columns)
        self.assertEqual(int(self.df[list(REQUIRED_COLUMNS)].isnull().sum().sum()), 0)
        summary = validate_events_dataframe(self.df)
        self.assertEqual(summary["row_count"], 87)

    def test_07_valid_node_and_edge_ids_and_ingestion_consistency(self):
        graph_summary = validate_graph(self.graph)
        stats = self.builder.get_summary_statistics()
        self.assertEqual(graph_summary["edge_count"], len(self.df))
        self.assertEqual(stats["total_edges"], len(self.df))
        self.assertEqual(
            stats["suspicious_edges_count"],
            int((self.df["is_suspicious"] == 1).sum()),
        )
        self.assertEqual(
            stats["normal_edges_count"],
            int((self.df["is_suspicious"] == 0).sum()),
        )

    def test_08_reproducibility_with_same_seed(self):
        sim1 = CyberBehaviorSimulator(seed=777)
        sim2 = CyberBehaviorSimulator(seed=777)
        df1 = sim1.generate_events(num_normal=40, num_suspicious=10)
        df2 = sim2.generate_events(num_normal=40, num_suspicious=10)
        pd.testing.assert_frame_equal(df1, df2)

    def test_09_no_silent_overwrite_and_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "events.csv")
            self.sim.save_events(self.df, csv_path, overwrite=False)
            self.assertTrue(os.path.exists(csv_path))

            # Attempting to save again without overwrite=True must raise FileExistsError
            with self.assertRaises(FileExistsError):
                self.sim.save_events(self.df, csv_path, overwrite=False)

            # Ingesting from CSV produces identical edge count
            csv_builder = HeterogeneousBehaviorGraphBuilder()
            csv_graph = csv_builder.ingest_csv(csv_path)
            self.assertEqual(csv_graph.number_of_edges(), len(self.df))
            self.assertEqual(csv_graph.number_of_nodes(), self.graph.number_of_nodes())

    def test_10_visualization_generates_png(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            vis = BehaviorGraphVisualizer(output_dir=tmpdir)
            out_png = vis.plot_graph(self.graph, save_filename="test_graph.png")
            self.assertTrue(os.path.exists(out_png))
            self.assertGreater(os.path.getsize(out_png), 10000)


if __name__ == "__main__":
    unittest.main(verbosity=2)


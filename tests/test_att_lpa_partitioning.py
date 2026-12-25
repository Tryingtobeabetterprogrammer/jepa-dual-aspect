import unittest

import pandas as pd

from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_representation.hetero_converter import HeterogeneousGraphConverter
from src.sampling import HeteroGraphSampler, SamplingConfig


class TestAttentionGuidedLabelPropagation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        events = pd.read_csv("data/raw/cyber_behavior_events_interleaved_seed2026_n90_s30.csv")
        graph = HeterogeneousBehaviorGraphBuilder().ingest_events_dataframe(events)
        cls.data = HeterogeneousGraphConverter().convert(graph).to_pyg_heterodata(
            include_reverse_edges=True
        )

    def test_relation_attention_and_partition_are_deterministic_and_leakage_safe(self):
        cfg = SamplingConfig(strategy="att_lpa", seed=303)
        first = HeteroGraphSampler(cfg).sample(self.data)
        second = HeteroGraphSampler(cfg).sample(self.data)
        self.assertTrue(first.leakage_check_passed)
        self.assertEqual(first.context_node_ids, second.context_node_ids)
        self.assertEqual(first.target_node_ids, second.target_node_ids)
        for ntype in first.context_data.node_types:
            self.assertEqual(
                set(first.context_node_ids[ntype]).intersection(first.target_node_ids[ntype]),
                set(),
            )
        self.assertGreater(sum(first.context_edge_counts.values()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

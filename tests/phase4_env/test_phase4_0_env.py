"""
Phase 4.0 Isolated AI Environment & Compatibility Verification Tests.
Tests PyTorch, PyTorch Geometric (HeteroData, HGTConv, Linear), CPU/GPU execution,
and end-to-end compatibility with the Phase 3/3.1 cybersecurity graph adapter.
"""

import os
import sys
import unittest

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
import torch.nn as nn
import torch_geometric
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear

from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES, CONFIRMED_RELATIONS
from src.graph_representation.hetero_converter import HeterogeneousGraphConverter
from src.graph_representation.reverse_edges import (
    build_reverse_message_passing_edges,
    validate_reverse_edge_bundle,
)
from src.graph_representation.validator import validate_hetero_bundle

INTERLEAVED_CSV = os.path.join(
    _PROJECT_ROOT,
    "data",
    "raw",
    "cyber_behavior_events_interleaved_seed2026_n90_s30.csv",
)


class TinyHeteroHGT(nn.Module):
    """Minimal HGTConv wrapper for Phase 4.0 forward/backward smoke testing only."""

    def __init__(self, metadata, in_dims, hidden_channels=16, num_heads=2):
        super().__init__()
        self.lin_dict = nn.ModuleDict(
            {ntype: Linear(in_dims[ntype], hidden_channels) for ntype in metadata[0]}
        )
        self.conv = HGTConv(hidden_channels, hidden_channels, metadata, heads=num_heads)

    def forward(self, x_dict, edge_index_dict):
        h_dict = {ntype: self.lin_dict[ntype](x).relu() for ntype, x in x_dict.items()}
        return self.conv(h_dict, edge_index_dict)


class TestPhase40Environment(unittest.TestCase):
    # 1. PyTorch import test
    def test_01_pytorch_import(self):
        self.assertTrue(hasattr(torch, "__version__"))
        self.assertIsInstance(torch.__version__, str)

    # 2. Tensor and gradient test
    def test_02_tensor_and_gradient_update(self):
        torch.manual_seed(42)
        layer = nn.Linear(4, 2)
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
        x = torch.randn(3, 4)
        target = torch.zeros(3, 2)

        before_weight = layer.weight.detach().clone()
        out = layer(x)
        loss = nn.functional.mse_loss(out, target)
        optimizer.zero_grad()
        loss.backward()

        self.assertIsNotNone(layer.weight.grad)
        self.assertGreater(float(layer.weight.grad.abs().sum()), 0.0)
        optimizer.step()
        self.assertFalse(torch.equal(before_weight, layer.weight.detach()))

    # 3. PyG import test
    def test_03_pyg_import(self):
        self.assertTrue(hasattr(torch_geometric, "__version__"))
        self.assertIsNotNone(HeteroData)
        self.assertIsNotNone(HGTConv)
        self.assertIsNotNone(Linear)

    # 4. Heterogeneous graph construction test (>=3 node types, multiple directed edge types)
    def test_04_artificial_heterodata_construction(self):
        data = HeteroData()
        data["Process"].x = torch.randn(3, 8)
        data["File"].x = torch.randn(2, 6)
        data["Network"].x = torch.randn(2, 4)
        data["Process", "READS_FILE", "File"].edge_index = torch.tensor(
            [[0, 1, 2], [0, 1, 0]], dtype=torch.long
        )
        data["Process", "CONNECTS_TO", "Network"].edge_index = torch.tensor(
            [[0, 2], [0, 1]], dtype=torch.long
        )
        data["File", "rev_READS_FILE", "Process"].edge_index = torch.tensor(
            [[0, 1, 0], [0, 1, 2]], dtype=torch.long
        )
        data["Network", "rev_CONNECTS_TO", "Process"].edge_index = torch.tensor(
            [[0, 1], [0, 2]], dtype=torch.long
        )

        self.assertEqual(set(data.node_types), {"Process", "File", "Network"})
        self.assertEqual(len(data.edge_types), 4)
        self.assertTrue(data.validate())

    # 5 & 6 & 7. HGTConv forward + backward test on CPU
    def test_05_06_07_hgtconv_forward_backward_cpu(self):
        torch.manual_seed(42)
        data = HeteroData()
        data["Process"].x = torch.randn(3, 8)
        data["File"].x = torch.randn(2, 6)
        data["Network"].x = torch.randn(2, 4)
        data["Process", "READS_FILE", "File"].edge_index = torch.tensor(
            [[0, 1, 2], [0, 1, 0]], dtype=torch.long
        )
        data["Process", "CONNECTS_TO", "Network"].edge_index = torch.tensor(
            [[0, 2], [0, 1]], dtype=torch.long
        )
        data["File", "rev_READS_FILE", "Process"].edge_index = torch.tensor(
            [[0, 1, 0], [0, 1, 2]], dtype=torch.long
        )
        data["Network", "rev_CONNECTS_TO", "Process"].edge_index = torch.tensor(
            [[0, 1], [0, 2]], dtype=torch.long
        )

        model = TinyHeteroHGT(
            metadata=data.metadata(),
            in_dims={"Process": 8, "File": 6, "Network": 4},
            hidden_channels=16,
            num_heads=2,
        )
        out_dict = model(data.x_dict, data.edge_index_dict)
        self.assertEqual(out_dict["Process"].shape, (3, 16))
        self.assertEqual(out_dict["File"].shape, (2, 16))
        self.assertEqual(out_dict["Network"].shape, (2, 16))

        loss = sum(v.pow(2).mean() for v in out_dict.values())
        loss.backward()
        has_grad = any(
            p.grad is not None and float(p.grad.abs().sum()) > 0.0
            for p in model.parameters()
        )
        self.assertTrue(has_grad)

    # 8. Optional GPU test (skipped gracefully if CUDA unavailable)
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU unavailable on this machine")
    def test_08_optional_gpu_execution(self):
        device = torch.device("cuda")
        x = torch.randn(4, 4, device=device)
        y = (x @ x.T).sum()
        self.assertEqual(y.device.type, "cuda")

    # 9. Project CSV-to-HeteroData compatibility test
    def test_09_project_csv_to_heterodata(self):
        self.assertTrue(os.path.exists(INTERLEAVED_CSV), f"Missing dataset: {INTERLEAVED_CSV}")
        builder = HeterogeneousBehaviorGraphBuilder()
        graph = builder.ingest_csv(INTERLEAVED_CSV)
        bundle = HeterogeneousGraphConverter().convert(graph)
        summary = validate_hetero_bundle(bundle)
        self.assertTrue(summary["valid"])

        hetero_data = bundle.to_pyg_heterodata(include_reverse_edges=False)
        self.assertIsInstance(hetero_data, HeteroData)
        self.assertTrue(hetero_data.validate())

        for ntype in CANONICAL_ENTITY_TYPES:
            self.assertEqual(hetero_data[ntype].x.dtype, torch.float32)
            self.assertEqual(hetero_data[ntype].x.shape[1], 39)
            self.assertEqual(len(hetero_data[ntype].node_ids), hetero_data[ntype].num_nodes)

        for triplet in bundle.edge_types:
            ei = hetero_data[triplet].edge_index
            ea = hetero_data[triplet].edge_attr
            self.assertEqual(ei.dtype, torch.long)
            self.assertEqual(ei.shape[0], 2)
            self.assertEqual(ea.dtype, torch.float32)
            self.assertEqual(ea.shape, (ei.shape[1], 45))

    # 10. Canonical node/relation schema preservation & empty node type handling
    def test_10_canonical_schema_and_empty_node_types(self):
        builder = HeterogeneousBehaviorGraphBuilder()
        graph = builder.ingest_csv(INTERLEAVED_CSV)
        bundle = HeterogeneousGraphConverter().convert(graph, include_empty_canonical_types=True)
        hetero_data = bundle.to_pyg_heterodata()

        self.assertEqual(set(hetero_data.node_types), set(CANONICAL_ENTITY_TYPES))
        self.assertEqual(len(hetero_data.edge_types), 13)
        observed_rels = {rel for _, rel, _ in hetero_data.edge_types}
        self.assertEqual(observed_rels, set(CONFIRMED_RELATIONS))

        # Verify empty canonical node types survive conversion to HeteroData safely
        import pandas as pd

        tiny_df = pd.read_csv(INTERLEAVED_CSV).head(2)
        tiny_graph = HeterogeneousBehaviorGraphBuilder().ingest_events_dataframe(tiny_df)
        tiny_bundle = HeterogeneousGraphConverter().convert(
            tiny_graph, include_empty_canonical_types=True
        )
        tiny_data = tiny_bundle.to_pyg_heterodata()
        self.assertEqual(set(tiny_data.node_types), set(CANONICAL_ENTITY_TYPES))
        empty_types = [t for t in CANONICAL_ENTITY_TYPES if tiny_data[t].num_nodes == 0]
        self.assertGreater(len(empty_types), 0)
        for et in empty_types:
            self.assertEqual(tiny_data[et].x.shape, (0, 39))

    # 11. Reverse-edge compatibility + HGTConv forward pass on full project graph
    def test_11_reverse_edge_pyg_and_hgtconv_compatibility(self):
        graph = HeterogeneousBehaviorGraphBuilder().ingest_csv(INTERLEAVED_CSV)
        bundle = HeterogeneousGraphConverter().convert(graph)
        rev_bundle = build_reverse_message_passing_edges(bundle)
        rev_summary = validate_reverse_edge_bundle(rev_bundle)
        self.assertTrue(rev_summary["valid"])

        hetero_data = bundle.to_pyg_heterodata(include_reverse_edges=True)
        self.assertEqual(len(hetero_data.edge_types), 26)
        for rev_triplet in rev_bundle.reverse_edge_types:
            self.assertTrue(hetero_data[rev_triplet].is_reverse_edge)

        torch.manual_seed(42)
        in_dims = {ntype: 39 for ntype in hetero_data.node_types}
        model = TinyHeteroHGT(
            metadata=hetero_data.metadata(),
            in_dims=in_dims,
            hidden_channels=16,
            num_heads=2,
        )
        out_dict = model(hetero_data.x_dict, hetero_data.edge_index_dict)
        for ntype in CANONICAL_ENTITY_TYPES:
            self.assertEqual(out_dict[ntype].shape, (hetero_data[ntype].num_nodes, 16))
            self.assertTrue(torch.isfinite(out_dict[ntype]).all())

    # 12. Reproducibility test
    def test_12_reproducibility(self):
        graph = HeterogeneousBehaviorGraphBuilder().ingest_csv(INTERLEAVED_CSV)
        b1 = HeterogeneousGraphConverter().convert(graph).to_pyg_heterodata(include_reverse_edges=True)
        b2 = HeterogeneousGraphConverter().convert(graph).to_pyg_heterodata(include_reverse_edges=True)
        for ntype in b1.node_types:
            self.assertTrue(torch.equal(b1[ntype].x, b2[ntype].x))
        for etype in b1.edge_types:
            self.assertTrue(torch.equal(b1[etype].edge_index, b2[etype].edge_index))
            self.assertTrue(torch.equal(b1[etype].edge_attr, b2[etype].edge_attr))

        in_dims = {ntype: 39 for ntype in b1.node_types}
        torch.manual_seed(123)
        m1 = TinyHeteroHGT(b1.metadata(), in_dims, hidden_channels=16, num_heads=2)
        out1 = m1(b1.x_dict, b1.edge_index_dict)

        torch.manual_seed(123)
        m2 = TinyHeteroHGT(b2.metadata(), in_dims, hidden_channels=16, num_heads=2)
        out2 = m2(b2.x_dict, b2.edge_index_dict)

        for ntype in b1.node_types:
            self.assertTrue(torch.allclose(out1[ntype], out2[ntype], atol=1e-6))


if __name__ == "__main__":
    unittest.main(verbosity=2)

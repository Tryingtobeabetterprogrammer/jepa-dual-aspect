"""
Phase 3 Pipeline Runner (Read-Only on Phase 2 Data):
Loads an existing validated Phase 2 CSV dataset, converts its heterogeneous behavior
graph into Phase 3 tensor representations, validates all invariants, and inspects
the leakage-safe temporal snapshot dataset interface without overwriting Phase 2 files.
"""

import argparse
import os
import sys
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_representation.dataset import BehaviorGraphDataset
from src.graph_representation.hetero_converter import (
    HeterogeneousGraphConverter,
    is_pyg_available,
)
from src.graph_representation.validator import validate_hetero_bundle


DEFAULT_INPUT_CSV = os.path.join(
    "data", "raw", "cyber_behavior_events_seed42_n60_s25.csv"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Phase 3 heterogeneous graph representation & validation."
    )
    parser.add_argument(
        "--input-csv",
        type=str,
        default=DEFAULT_INPUT_CSV,
        help="Path to an existing Phase 2 events CSV file",
    )
    parser.add_argument(
        "--window-seconds",
        type=int,
        default=180,
        help="Temporal window size in seconds for snapshot dataset preview",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    csv_path = (
        args.input_csv
        if os.path.isabs(args.input_csv)
        else os.path.join(project_root, args.input_csv)
    )

    print("=========================================================================")
    print(" Dual-Aspect Graph-JEPA: Phase 3 Graph Representation & Data Preparation")
    print("=========================================================================\n")

    print(f"[1/4] Loading Phase 2 CSV (read-only):\n      {csv_path}")
    df = pd.read_csv(csv_path)
    builder = HeterogeneousBehaviorGraphBuilder()
    graph = builder.ingest_events_dataframe(df)
    print(f"      - Loaded {len(df)} events -> {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges\n")

    print("[2/4] Converting to Phase 3 HeterogeneousGraphBundle...")
    converter = HeterogeneousGraphConverter()
    bundle = converter.convert(graph)
    val_summary = validate_hetero_bundle(bundle)
    print(f"      - Validation passed:     {val_summary['valid']}")
    print(f"      - Canonical node types:  {val_summary['canonical_node_types']}/8")
    print(f"      - Confirmed relations:   {len(val_summary['confirmed_relations_present'])}/10 (of 12 synopsis)")
    print(f"      - Edge triplet types:    {val_summary['edge_triplet_types']}")
    print(f"      - Node feature dim:      {val_summary['node_feature_dim']}")
    print(f"      - Edge feature dim:      {val_summary['edge_feature_dim']}")
    print(f"      - PyG HeteroData ready:  {is_pyg_available()}\n")

    print("[3/4] Node Feature Tensor Shapes (`x_dict`):")
    for ntype in bundle.node_types:
        print(f"      * {ntype:<12}: x={bundle.x_dict[ntype].shape}, y={bundle.node_labels_dict[ntype].shape}")

    print(f"\n[4/4] Temporal Snapshot Dataset Interface (window={args.window_seconds}s):")
    dataset = BehaviorGraphDataset.from_temporal_windows(df, window_seconds=args.window_seconds)
    ds_summary = dataset.summary()
    print(f"      - Total snapshots:       {ds_summary['num_samples']}")
    print(f"      - Independent splits ok: {ds_summary['has_independent_splits']}")
    if dataset.has_independent_splits:
        train_ds, val_ds, test_ds = dataset.chronological_split()
        print(f"      - Chronological split:   train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    else:
        print(f"      - Split limitation:      {ds_summary['limitation']}")

    print("\n=========================================================================")
    print(" Phase 3 Representation Verified (Phase 2 files untouched)")
    print("=========================================================================")


if __name__ == "__main__":
    main()

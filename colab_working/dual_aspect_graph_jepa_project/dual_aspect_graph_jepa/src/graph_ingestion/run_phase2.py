"""
Phase 2 Complete Pipeline Runner:
1. Uses shared Phase2Config (seed, event counts, non-destructive output paths).
2. Simulates or loads multi-faceted cybersecurity behavior events.
3. Ingests events into a Heterogeneous Behavior Graph (NetworkX MultiDiGraph).
4. Validates canonical 8 entity types, 12 relations, per-edge permissions, and attribution.
5. Generates visual graph diagram saved to data/processed/.
"""

import argparse
import os
import sys
import pandas as pd

# Ensure local imports work reliably
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.graph_ingestion.config import Phase2Config
from src.graph_ingestion.simulator import CyberBehaviorSimulator
from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_ingestion.visualizer import BehaviorGraphVisualizer
from src.graph_ingestion.schema import (
    CANONICAL_ENTITY_TYPES,
    CONFIRMED_RELATIONS,
    EXPECTED_RELATION_COUNT,
    validate_events_dataframe,
    validate_graph,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Run Phase 2 Behavior Simulator & Graph Ingestion.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--num-normal", type=int, default=50, help="Number of normal events")
    parser.add_argument("--num-suspicious", type=int, default=15, help="Number of suspicious events")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("interleaved", "sequential"),
        default="interleaved",
        help="Event timeline generation mode",
    )
    parser.add_argument("--output-csv", type=str, default=None, help="Custom output CSV path")
    parser.add_argument("--output-image", type=str, default=None, help="Custom output PNG path")
    parser.add_argument("--input-csv", type=str, default=None, help="Ingest an existing CSV instead of simulating")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output CSV")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Phase2Config(
        seed=args.seed,
        num_normal=args.num_normal,
        num_suspicious=args.num_suspicious,
        generation_mode=args.mode,
        output_csv=args.output_csv,
        output_image=args.output_image,
        overwrite=args.overwrite,
    )

    print("=========================================================================")
    print(" Dual-Aspect Graph-JEPA: Phase 2 Behavior Simulator & Graph Ingestion")
    print("=========================================================================\n")

    # Step 1: Simulate or Load Cybersecurity Behavior Events
    if args.input_csv:
        csv_path = (
            args.input_csv
            if os.path.isabs(args.input_csv)
            else os.path.join(project_root, args.input_csv)
        )
        print(f"[1/4] Loading Existing Cyber Behavior Events from:\n      {csv_path}")
        df_events = pd.read_csv(csv_path)
    else:
        print(f"[1/4] Simulating Cyber Behavior Events (seed={cfg.seed}, normal={cfg.num_normal}, suspicious={cfg.num_suspicious}, mode={cfg.generation_mode})...")
        simulator = CyberBehaviorSimulator(seed=cfg.seed)
        df_events = simulator.generate_events(
            num_normal=cfg.num_normal,
            num_suspicious=cfg.num_suspicious,
            interleave=(cfg.generation_mode == "interleaved"),
        )
        csv_path = cfg.resolve_csv_path(project_root=project_root)
        simulator.save_events(df_events, csv_path, overwrite=cfg.overwrite)
        print(f"      - Saved events to:      {csv_path}")

    df_validation = validate_events_dataframe(df_events)
    print(f"      - Total events:         {df_validation['row_count']}")
    print(f"      - Normal events:        {len(df_events[df_events['is_suspicious'] == 0])}")
    print(f"      - Suspicious events:    {len(df_events[df_events['is_suspicious'] == 1])}\n")

    # Step 2: Construct & Validate Heterogeneous Behavior Graph
    print("[2/4] Constructing Heterogeneous Behavior Graph (NetworkX)...")
    builder = HeterogeneousBehaviorGraphBuilder()
    graph = builder.ingest_events_dataframe(df_events)
    graph_validation = validate_graph(graph)
    stats = builder.get_summary_statistics()

    print(f"      - Total Unique Entities (Nodes):  {stats['total_nodes']}")
    print(f"      - Total Behavioral Edges:         {stats['total_edges']}")
    print(f"      - Normal Interactions:            {stats['normal_edges_count']}")
    print(f"      - Suspicious / Anomaly Edges:     {stats['suspicious_edges_count']}\n")

    # Step 3: Breakdown Canonical Entity & Relation Types
    print("[3/4] Heterogeneous Graph Schema Breakdown:")
    print(f"      --- Canonical Entity Types ({len(graph_validation['canonical_node_types'])}/{len(CANONICAL_ENTITY_TYPES)}) ---")
    for ntype, count in sorted(stats["node_type_distribution"].items()):
        print(f"        * {ntype:<18}: {count} nodes")

    print(f"\n      --- Canonical Relations ({len(graph_validation['relations'])}/{EXPECTED_RELATION_COUNT}) ---")
    for rel, count in sorted(stats["relation_distribution"].items()):
        print(f"        * {rel:<22}: {count} events")

    # Step 4: Visualize Behavior Graph
    print("\n[4/4] Generating Graph Visualization (Matplotlib + NetworkX)...")
    image_path = cfg.resolve_image_path(project_root=project_root)
    visualizer = BehaviorGraphVisualizer(output_dir=os.path.join(project_root, cfg.processed_dir))
    vis_path = visualizer.plot_graph(graph, output_path=image_path)
    print(f"      - Graph diagram successfully saved to:\n        {vis_path}\n")

    print("=========================================================================")
    print(" Phase 2 Pipeline Run Complete (Schema: 8/8 Entities, 12/12 Relations)")
    print("=========================================================================")


if __name__ == "__main__":
    main()

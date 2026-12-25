"""
Phase 4.6B CLI Script for Reproducible Dataset Expansion and Auditing.

Usage:
    python scripts/generate_expanded_dataset.py --scale small --overwrite
"""

import argparse
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.data_pipeline import (
    DatasetAuditor,
    DatasetExpansionConfig,
    PRESET_SCALES,
    RunSplitManager,
    ScalableBehaviorGenerator,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate and audit expanded multi-run synthetic datasets (Phase 4.6B)."
    )
    parser.add_argument(
        "--scale",
        type=str,
        choices=tuple(PRESET_SCALES.keys()),
        default="small",
        help="Dataset scale preset",
    )
    parser.add_argument("--num-runs", type=int, default=None, help="Optional override for num_runs")
    parser.add_argument("--base-seed", type=int, default=2026, help="Base random seed")
    parser.add_argument("--output-dir", type=str, default="data/expanded", help="Output base directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing scale directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {
        "base_seed": args.base_seed,
        "output_dir": args.output_dir,
        "overwrite": args.overwrite,
    }
    if args.num_runs is not None:
        overrides["num_runs"] = args.num_runs

    cfg = DatasetExpansionConfig.from_preset(args.scale, **overrides)
    generator = ScalableBehaviorGenerator(cfg)
    runs = generator.generate_all_runs()

    splitter = RunSplitManager(cfg)
    split_result = splitter.split_runs(runs)
    out_dir = splitter.save_splits(split_result)

    report = DatasetAuditor.audit(split_result)
    json_path, md_path = DatasetAuditor.save_reports(report, out_dir)

    print(f"Generated '{cfg.scale_name}' dataset at: {out_dir}")
    print(f"Events: {report['total_events']}, Windows: {report['total_windows']}, Leakage-free: {report['leakage_free']}")
    print(f"Audit JSON: {json_path}")
    print(f"Audit Summary: {md_path}")


if __name__ == "__main__":
    main()

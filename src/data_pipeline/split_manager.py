"""
Phase 4.6B Run-Level Dataset Split Manager.

Assigns entire independent simulation runs to train/val/test splits so that
zero runs, zero entity IDs, and zero temporal windows overlap across splits.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Dict, List

from src.data_pipeline.expansion_config import DatasetExpansionConfig
from src.data_pipeline.scalable_generator import SimulationRunRecord
from src.graph_representation.dataset import BehaviorGraphDataset, GraphSample


@dataclass
class SplitDatasetResult:
    """Holds run-level train/val/test splits and converted temporal window datasets."""

    runs_by_split: Dict[str, List[SimulationRunRecord]]
    datasets_by_split: Dict[str, BehaviorGraphDataset]
    manifest: Dict[str, Any]


class RunSplitManager:
    """Splits independent `SimulationRunRecord`s into train/val/test without leakage."""

    def __init__(self, config: DatasetExpansionConfig):
        config.validate()
        self.config = config

    def split_runs(self, runs: List[SimulationRunRecord]) -> SplitDatasetResult:
        if len(runs) < 3:
            raise ValueError(
                f"At least 3 independent runs required for train/val/test split, got {len(runs)}."
            )

        rng = random.Random(self.config.base_seed + 999)
        shuffled = list(runs)
        rng.shuffle(shuffled)

        n = len(shuffled)
        n_train = max(1, int(round(n * self.config.train_ratio)))
        n_val = max(1, int(round(n * self.config.val_ratio)))
        while n_train + n_val >= n:
            if n_train > 1:
                n_train -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                raise ValueError("Cannot allocate at least 1 run per split.")

        runs_by_split = {
            "train": shuffled[:n_train],
            "val": shuffled[n_train : n_train + n_val],
            "test": shuffled[n_train + n_val :],
        }

        datasets_by_split: Dict[str, BehaviorGraphDataset] = {}
        manifest_runs: List[Dict[str, Any]] = []

        for split_name, split_runs in runs_by_split.items():
            samples: List[GraphSample] = []
            for run in split_runs:
                win_ds = BehaviorGraphDataset.from_temporal_windows(
                    run.events_df,
                    window_seconds=self.config.window_seconds,
                )
                for s in win_ds.samples:
                    samples.append(
                        GraphSample(
                            sample_id=f"{run.run_id}_{s.sample_id}",
                            bundle=s.bundle,
                            window_start=s.window_start,
                            window_end=s.window_end,
                        )
                    )
                manifest_runs.append(
                    {
                        "run_id": run.run_id,
                        "run_seed": run.run_seed,
                        "split": split_name,
                        "normal_scenario": run.normal_scenario,
                        "suspicious_scenario": run.suspicious_scenario,
                        "num_events": run.num_events,
                        "num_normal": run.num_normal,
                        "num_suspicious": run.num_suspicious,
                        "num_windows": len(win_ds.samples),
                        "start_time": run.start_time,
                        "end_time": run.end_time,
                    }
                )
            datasets_by_split[split_name] = BehaviorGraphDataset(
                samples=samples,
                source_description=f"{self.config.scale_name}:{split_name}",
            )

        manifest = {
            "scale_name": self.config.scale_name,
            "base_seed": self.config.base_seed,
            "window_seconds": self.config.window_seconds,
            "num_runs": len(runs),
            "split_run_counts": {k: len(v) for k, v in runs_by_split.items()},
            "split_window_counts": {k: len(v) for k, v in datasets_by_split.items()},
            "runs": manifest_runs,
        }

        return SplitDatasetResult(
            runs_by_split=runs_by_split,
            datasets_by_split=datasets_by_split,
            manifest=manifest,
        )

    def save_splits(self, split_result: SplitDatasetResult) -> Path:
        base_dir = Path(self.config.output_dir) / self.config.scale_name
        if base_dir.exists() and not self.config.overwrite:
            existing_manifest = base_dir / "manifest.json"
            if existing_manifest.exists():
                raise FileExistsError(
                    f"Output directory already exists: {base_dir}. Pass overwrite=True to replace."
                )

        base_dir.mkdir(parents=True, exist_ok=True)
        for split_name, split_runs in split_result.runs_by_split.items():
            split_dir = base_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            for run in split_runs:
                run.events_df.to_csv(split_dir / f"{run.run_id}.csv", index=False)

        with (base_dir / "manifest.json").open("w", encoding="utf-8") as fh:
            json.dump(split_result.manifest, fh, indent=2)

        return base_dir

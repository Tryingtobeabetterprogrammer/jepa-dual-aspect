"""
Leakage-Safe Dataset & Temporal Snapshot Interface (Phase 3).

IMPORTANT DESIGN GUARDRAIL:
A single static behavior graph CANNOT be randomly split at the node level into
train/val/test sets without graph-structural leakage. This dataset interface supports:
1. Multiple independent graph bundles (e.g., separate simulation seeds or host logs), OR
2. Strictly chronological, non-overlapping temporal window snapshots from an event stream.
If fewer than 3 independent graphs/snapshots are available, chronological splitting
raises a clear error rather than fabricating an invalid train/val/test evaluation.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import pandas as pd

from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_ingestion.schema import validate_events_dataframe
from src.graph_representation.hetero_converter import (
    HeterogeneousGraphBundle,
    HeterogeneousGraphConverter,
)
from src.graph_representation.validator import validate_hetero_bundle


@dataclass
class GraphSample:
    sample_id: str
    bundle: HeterogeneousGraphBundle
    window_start: Optional[str] = None
    window_end: Optional[str] = None


class BehaviorGraphDataset:
    """
    Container for independent heterogeneous behavior graph samples or
    chronologically ordered temporal snapshots.
    """

    def __init__(self, samples: List[GraphSample], source_description: str = ""):
        if not samples:
            raise ValueError("BehaviorGraphDataset requires at least one GraphSample.")
        self.samples = samples
        self.source_description = source_description

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> GraphSample:
        return self.samples[idx]

    @property
    def has_independent_splits(self) -> bool:
        return len(self.samples) >= 3

    def summary(self) -> Dict[str, object]:
        return {
            "num_samples": len(self.samples),
            "source_description": self.source_description,
            "has_independent_splits": self.has_independent_splits,
            "sample_ids": [s.sample_id for s in self.samples],
            "limitation": (
                None
                if self.has_independent_splits
                else "Single-graph or <3 snapshots only; do not perform train/val/test evaluation."
            ),
        }

    def chronological_split(
        self,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ) -> Tuple["BehaviorGraphDataset", "BehaviorGraphDataset", "BehaviorGraphDataset"]:
        """
        Performs a strictly chronological (non-shuffled) split across independent
        samples or temporal snapshots. Raises ValueError if fewer than 3 samples exist.
        """
        n = len(self.samples)
        if n < 3:
            raise ValueError(
                f"Cannot create leakage-safe train/val/test split from {n} graph sample(s). "
                "Generate multiple independent graphs or smaller temporal windows (>= 3) first."
            )
        if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0) or (train_ratio + val_ratio >= 1.0):
            raise ValueError("Invalid split ratios: train_ratio + val_ratio must be < 1.0.")

        train_end = max(1, int(n * train_ratio))
        val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))
        if val_end >= n:
            val_end = n - 1
            train_end = min(train_end, val_end - 1)

        return (
            BehaviorGraphDataset(self.samples[:train_end], f"{self.source_description} [train]"),
            BehaviorGraphDataset(self.samples[train_end:val_end], f"{self.source_description} [val]"),
            BehaviorGraphDataset(self.samples[val_end:], f"{self.source_description} [test]"),
        )

    @classmethod
    def from_single_csv(
        cls,
        csv_path: str,
        converter: Optional[HeterogeneousGraphConverter] = None,
    ) -> "BehaviorGraphDataset":
        """Loads a single CSV as a 1-sample dataset (explicitly flagged as non-splittable)."""
        try:
            df = pd.read_csv(csv_path)
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"CSV file is empty: {csv_path}") from exc

        validate_events_dataframe(df)
        try:
            pd.to_datetime(df["timestamp"], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid timestamp value in CSV '{csv_path}': {exc}") from exc

        conv = converter or HeterogeneousGraphConverter()
        builder = HeterogeneousBehaviorGraphBuilder()
        graph = builder.ingest_events_dataframe(df)
        bundle = conv.convert(graph)
        validate_hetero_bundle(bundle)
        return cls(
            samples=[GraphSample(sample_id="single_graph_0", bundle=bundle)],
            source_description=f"single_csv:{csv_path}",
        )

    @classmethod
    def from_temporal_windows(
        cls,
        df: pd.DataFrame,
        window_seconds: int = 180,
        converter: Optional[HeterogeneousGraphConverter] = None,
    ) -> "BehaviorGraphDataset":
        """
        Slices an event DataFrame into strictly chronological, non-overlapping time windows
        and converts each window independently into a validated HeterogeneousGraphBundle.
        """
        validate_events_dataframe(df)
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")

        conv = converter or HeterogeneousGraphConverter()
        work_df = df.copy()
        work_df["_parsed_ts"] = pd.to_datetime(work_df["timestamp"])
        work_df = work_df.sort_values("_parsed_ts").reset_index(drop=True)

        start_ts = work_df["_parsed_ts"].iloc[0]
        work_df["_window_idx"] = (
            (work_df["_parsed_ts"] - start_ts).dt.total_seconds() // window_seconds
        ).astype(int)

        samples: List[GraphSample] = []
        for win_idx, group_df in work_df.groupby("_window_idx", sort=True):
            clean_df = group_df.drop(columns=["_parsed_ts", "_window_idx"]).reset_index(drop=True)
            builder = HeterogeneousBehaviorGraphBuilder()
            graph = builder.ingest_events_dataframe(clean_df)
            bundle = conv.convert(graph)
            validate_hetero_bundle(bundle)
            samples.append(
                GraphSample(
                    sample_id=f"window_{int(win_idx):03d}",
                    bundle=bundle,
                    window_start=str(clean_df["timestamp"].iloc[0]),
                    window_end=str(clean_df["timestamp"].iloc[-1]),
                )
            )

        return cls(
            samples=samples,
            source_description=f"temporal_windows:{window_seconds}s",
        )

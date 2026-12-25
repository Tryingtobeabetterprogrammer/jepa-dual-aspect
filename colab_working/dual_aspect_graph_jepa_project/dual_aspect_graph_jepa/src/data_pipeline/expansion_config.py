"""
Phase 4.6B Configuration for Scalable, Reproducible Synthetic Dataset Expansion.
"""

from dataclasses import dataclass
from typing import Any, Dict

PRESET_SCALES: Dict[str, Dict[str, Any]] = {
    "small": {
        "num_runs": 6,
        "events_per_run_min": 80,
        "events_per_run_max": 120,
        "suspicious_ratio_min": 0.15,
        "suspicious_ratio_max": 0.30,
        "window_seconds": 180,
    },
    "medium": {
        "num_runs": 15,
        "events_per_run_min": 150,
        "events_per_run_max": 250,
        "suspicious_ratio_min": 0.15,
        "suspicious_ratio_max": 0.30,
        "window_seconds": 180,
    },
    "large": {
        "num_runs": 30,
        "events_per_run_min": 250,
        "events_per_run_max": 400,
        "suspicious_ratio_min": 0.12,
        "suspicious_ratio_max": 0.28,
        "window_seconds": 180,
    },
}


@dataclass(frozen=True)
class DatasetExpansionConfig:
    """Configuration for multi-run synthetic dataset generation and run-level splitting."""

    scale_name: str = "medium"
    num_runs: int = 15
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    events_per_run_min: int = 150
    events_per_run_max: int = 250
    suspicious_ratio_min: float = 0.15
    suspicious_ratio_max: float = 0.30
    base_seed: int = 2026
    window_seconds: int = 180
    output_dir: str = "data/expanded"
    overwrite: bool = False

    def validate(self) -> None:
        if self.num_runs < 3:
            raise ValueError(
                f"num_runs must be >= 3 to guarantee independent train/val/test runs, got {self.num_runs}."
            )
        if not (0.0 < self.train_ratio < 1.0) or not (0.0 < self.val_ratio < 1.0):
            raise ValueError("train_ratio and val_ratio must be in (0.0, 1.0).")
        if self.train_ratio + self.val_ratio >= 1.0:
            raise ValueError(
                f"train_ratio ({self.train_ratio}) + val_ratio ({self.val_ratio}) must be < 1.0."
            )
        if self.events_per_run_min <= 0 or self.events_per_run_max < self.events_per_run_min:
            raise ValueError(
                f"Invalid events_per_run range: [{self.events_per_run_min}, {self.events_per_run_max}]."
            )
        if not (0.0 < self.suspicious_ratio_min <= self.suspicious_ratio_max < 1.0):
            raise ValueError(
                f"Invalid suspicious_ratio range: [{self.suspicious_ratio_min}, {self.suspicious_ratio_max}]."
            )
        if self.window_seconds <= 0:
            raise ValueError(f"window_seconds must be > 0, got {self.window_seconds}.")

    @classmethod
    def from_preset(cls, scale: str, **overrides: Any) -> "DatasetExpansionConfig":
        key = scale.strip().lower()
        if key not in PRESET_SCALES:
            raise ValueError(
                f"Unknown preset scale '{scale}'. Expected one of {tuple(PRESET_SCALES.keys())}."
            )
        params = dict(PRESET_SCALES[key])
        params["scale_name"] = key
        params.update(overrides)
        cfg = cls(**params)
        cfg.validate()
        return cfg

"""
Phase 4.6A Metrics Logger for Dual-Aspect Graph-JEPA Training.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import List, Optional, Tuple

import torch


def get_gpu_memory_mb(device: torch.device) -> Tuple[Optional[float], Optional[float]]:
    """
    Returns `(allocated_mb, max_allocated_mb)` when `device.type == 'cuda'` and CUDA
    is available; otherwise returns `(None, None)`.
    """
    if device.type == "cuda" and torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)
        max_allocated = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        return round(allocated, 3), round(max_allocated, 3)
    return None, None


@dataclass
class EpochMetrics:
    """Structured per-epoch training and validation diagnostics."""

    epoch: int
    train_loss: Optional[float]
    val_loss: Optional[float]
    train_valid_samples: int
    train_skipped_samples: int
    val_valid_samples: int
    val_skipped_samples: int
    learning_rate: float
    epoch_duration_sec: float
    grad_norm: Optional[float]
    device: str
    gpu_memory_allocated_mb: Optional[float] = None
    gpu_memory_max_allocated_mb: Optional[float] = None


class MetricsLogger:
    """Records `EpochMetrics` in memory and optionally writes JSONL logs."""

    def __init__(self, log_dir: Optional[str] = None, log_to_console: bool = False):
        self.log_to_console = log_to_console
        self.history: List[EpochMetrics] = []
        self.log_file: Optional[Path] = None
        if log_dir is not None:
            log_path = Path(log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            self.log_file = log_path / "training_metrics.jsonl"

    def log_epoch(self, metrics: EpochMetrics) -> None:
        self.history.append(metrics)
        if self.log_file is not None:
            with self.log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(metrics)) + "\n")
        if self.log_to_console:
            t_loss = f"{metrics.train_loss:.6f}" if metrics.train_loss is not None else "N/A"
            v_loss = f"{metrics.val_loss:.6f}" if metrics.val_loss is not None else "N/A"
            print(
                f"[Epoch {metrics.epoch}] train_loss={t_loss} val_loss={v_loss} "
                f"valid={metrics.train_valid_samples} skipped={metrics.train_skipped_samples} "
                f"lr={metrics.learning_rate:.2e} time={metrics.epoch_duration_sec:.2f}s "
                f"device={metrics.device}"
            )

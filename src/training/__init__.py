"""
Phase 4.6A Training Engine Package for Dual-Aspect Graph-JEPA.
"""

from src.training.checkpoint_manager import CheckpointManager
from src.training.metrics_logger import EpochMetrics, MetricsLogger, get_gpu_memory_mb
from src.training.trainer import (
    GraphJEPATrainer,
    move_hetero_data_to_device,
    set_global_reproducibility_seed,
)
from src.training.training_config import TrainingConfig, resolve_device

__all__ = [
    "TrainingConfig",
    "resolve_device",
    "EpochMetrics",
    "MetricsLogger",
    "get_gpu_memory_mb",
    "CheckpointManager",
    "GraphJEPATrainer",
    "move_hetero_data_to_device",
    "set_global_reproducibility_seed",
]

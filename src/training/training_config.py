"""
Phase 4.6A Training Configuration and Device Resolution Utilities.
"""

from dataclasses import dataclass
from typing import Optional

import torch


def resolve_device(device_spec: str) -> torch.device:
    """
    Resolves a device string ('auto', 'cpu', 'cuda', 'cuda:<idx>') into a `torch.device`.
    Raises ValueError for unsupported device specs and RuntimeError if CUDA is requested
    but unavailable.
    """
    if not isinstance(device_spec, str) or not device_spec.strip():
        raise ValueError(f"Invalid device specification: {device_spec!r}.")

    spec = device_spec.strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda" or spec.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Device '{device_spec}' requested, but CUDA is not available on this machine."
            )
        if spec.startswith("cuda:"):
            idx_str = spec.split(":", 1)[1]
            if not idx_str.isdigit():
                raise ValueError(f"Invalid CUDA device index in '{device_spec}'.")
            idx = int(idx_str)
            if idx >= torch.cuda.device_count():
                raise RuntimeError(
                    f"CUDA device index {idx} out of range (available: {torch.cuda.device_count()})."
                )
        return torch.device(spec)

    raise ValueError(
        f"Unsupported device '{device_spec}'. Expected 'auto', 'cpu', 'cuda', or 'cuda:<idx>'."
    )


@dataclass(frozen=True)
class TrainingConfig:
    """
    Reproducible configuration for `GraphJEPATrainer` (Phase 4.6A).
    """

    epochs: int = 3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    samples_per_epoch: int = 4
    val_frequency: int = 1
    ema_tau: float = 0.996
    grad_clip_norm: Optional[float] = 1.0
    device: str = "auto"
    seed: int = 42
    checkpoint_dir: str = "checkpoints"
    save_every_epochs: int = 1
    log_dir: Optional[str] = None
    log_to_console: bool = False
    fail_on_non_finite_loss: bool = True

    def validate(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}.")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}.")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}.")
        if self.samples_per_epoch <= 0:
            raise ValueError(
                f"samples_per_epoch must be > 0, got {self.samples_per_epoch}."
            )
        if self.val_frequency <= 0:
            raise ValueError(f"val_frequency must be > 0, got {self.val_frequency}.")
        if not (0.0 <= self.ema_tau < 1.0):
            raise ValueError(f"ema_tau must be in [0.0, 1.0), got {self.ema_tau}.")
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0.0:
            raise ValueError(
                f"grad_clip_norm must be > 0 when set, got {self.grad_clip_norm}."
            )
        if self.save_every_epochs < 0:
            raise ValueError(
                f"save_every_epochs must be >= 0, got {self.save_every_epochs}."
            )
        resolve_device(self.device)

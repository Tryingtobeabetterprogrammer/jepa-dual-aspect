"""
Configuration for Phase 4.4 Heterogeneous Graph Sampling and Context/Target Selection.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

VALID_SAMPLING_STRATEGIES: Tuple[str, ...] = (
    "att_lpa",
    "connectivity_bfs",
    "stratified_random",
    "random_node",
)


class InsufficientGraphError(ValueError):
    """Raised when strict_min_nodes=True and a graph cannot satisfy minimum node counts."""


@dataclass(frozen=True)
class SamplingConfig:
    """
    Reproducible configuration for leakage-safe Context and Target patch sampling
    on PyTorch Geometric `HeteroData` graphs.

    Defaults are tuned for the Phase 2/3 synthetic behavior graphs (~19 nodes, 8 types)
    while scaling cleanly to larger graphs.
    """

    context_ratio: float = 0.55
    target_ratio: float = 0.35
    min_context_nodes: int = 1
    min_target_nodes: int = 1
    max_context_nodes: Optional[int] = None
    max_target_nodes: Optional[int] = None
    strategy: str = "connectivity_bfs"
    seed: int = 42
    prefer_connected: bool = True
    allow_shared_anchors: bool = False
    max_shared_anchors: int = 0
    strict_min_nodes: bool = False

    def validate(self) -> None:
        if not (0.0 < self.context_ratio < 1.0):
            raise ValueError(
                f"context_ratio must be in (0.0, 1.0), got {self.context_ratio}."
            )
        if not (0.0 < self.target_ratio < 1.0):
            raise ValueError(
                f"target_ratio must be in (0.0, 1.0), got {self.target_ratio}."
            )
        if not self.allow_shared_anchors and (self.context_ratio + self.target_ratio > 1.0 + 1e-9):
            raise ValueError(
                f"context_ratio ({self.context_ratio}) + target_ratio ({self.target_ratio}) "
                "cannot exceed 1.0 when allow_shared_anchors=False."
            )
        if self.min_context_nodes < 0:
            raise ValueError(
                f"min_context_nodes must be >= 0, got {self.min_context_nodes}."
            )
        if self.min_target_nodes < 0:
            raise ValueError(
                f"min_target_nodes must be >= 0, got {self.min_target_nodes}."
            )
        if self.min_context_nodes == 0 and self.min_target_nodes == 0:
            raise ValueError(
                "At least one of min_context_nodes or min_target_nodes must be > 0."
            )
        if self.max_context_nodes is not None:
            if self.max_context_nodes <= 0 or self.max_context_nodes < self.min_context_nodes:
                raise ValueError(
                    f"max_context_nodes ({self.max_context_nodes}) must be > 0 and "
                    f">= min_context_nodes ({self.min_context_nodes})."
                )
        if self.max_target_nodes is not None:
            if self.max_target_nodes <= 0 or self.max_target_nodes < self.min_target_nodes:
                raise ValueError(
                    f"max_target_nodes ({self.max_target_nodes}) must be > 0 and "
                    f">= min_target_nodes ({self.min_target_nodes})."
                )
        if self.strategy not in VALID_SAMPLING_STRATEGIES:
            raise ValueError(
                f"Invalid sampling strategy '{self.strategy}'. "
                f"Expected one of {VALID_SAMPLING_STRATEGIES}."
            )
        if not isinstance(self.allow_shared_anchors, bool):
            raise TypeError("allow_shared_anchors must be a boolean.")
        if not self.allow_shared_anchors and self.max_shared_anchors != 0:
            raise ValueError(
                "max_shared_anchors must be 0 when allow_shared_anchors=False."
            )
        if self.allow_shared_anchors and self.max_shared_anchors <= 0:
            raise ValueError(
                "max_shared_anchors must be > 0 when allow_shared_anchors=True."
            )

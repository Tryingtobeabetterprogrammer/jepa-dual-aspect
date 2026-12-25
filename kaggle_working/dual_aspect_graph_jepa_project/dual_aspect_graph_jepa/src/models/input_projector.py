"""
Typed Input Feature Projector for Canonical Cybersecurity Entity Types.
Maps per-type node features [N_t, input_dim] -> [N_t, hidden_dim] using
separate learned parameters per canonical node type.
"""

from typing import Dict, Sequence
import torch
import torch.nn as nn
from torch import Tensor

from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES


class TypedInputProjector(nn.Module):
    """
    Projects heterogeneous node feature matrices from `input_dim` (default 39)
    into a shared `hidden_dim` (default 32) using `nn.ModuleDict` with
    independent `Linear -> LayerNorm -> GELU` blocks per canonical entity type.
    """

    def __init__(
        self,
        node_types: Sequence[str] = CANONICAL_ENTITY_TYPES,
        input_dim: int = 39,
        hidden_dim: int = 32,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        if not node_types:
            raise ValueError("node_types must be non-empty.")
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim and hidden_dim must be positive.")

        self.node_types = tuple(node_types)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.projections = nn.ModuleDict()
        for ntype in self.node_types:
            layers = [nn.Linear(input_dim, hidden_dim)]
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            self.projections[ntype] = nn.Sequential(*layers)

    def forward(self, x_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """
        Validates and projects node features for each present canonical node type.
        Zero-node tensors `(0, input_dim)` are projected safely to `(0, hidden_dim)`.
        """
        out_dict: Dict[str, Tensor] = {}
        for ntype, x in x_dict.items():
            if ntype not in self.projections:
                raise ValueError(
                    f"Unsupported node type '{ntype}'. Expected one of {self.node_types}."
                )
            if not isinstance(x, Tensor):
                raise TypeError(f"Expected Tensor for node type '{ntype}', got {type(x)}.")
            if x.ndim != 2 or x.shape[1] != self.input_dim:
                raise ValueError(
                    f"Invalid feature shape for node type '{ntype}': expected (*, {self.input_dim}), "
                    f"got {tuple(x.shape)}."
                )
            if not torch.isfinite(x).all():
                raise ValueError(
                    f"Non-finite values (NaN or Inf) detected in input features for '{ntype}'."
                )

            # Empty node type (0, input_dim) -> (0, hidden_dim) without invoking LayerNorm on empty batch issues
            if x.shape[0] == 0:
                out_dict[ntype] = x.new_zeros((0, self.hidden_dim))
            else:
                out_dict[ntype] = self.projections[ntype](x)

        return out_dict

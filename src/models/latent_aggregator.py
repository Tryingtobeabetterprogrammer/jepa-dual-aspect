"""
Type-Aware Latent Aggregation for Phase 4.5 Graph-JEPA.

Aggregates heterogeneous node-level embeddings `{node_type: Tensor[N_t, hidden_dim]}`
into a fixed-dimensional patch latent vector of size:
    len(CANONICAL_ENTITY_TYPES) * hidden_dim + len(CANONICAL_ENTITY_TYPES)
    = 8 * 32 + 8 = 264
using canonical node-type ordering and explicit type-presence indicators.
"""

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES


@dataclass
class LatentAggregationOutput:
    """Structured output of `TypeAwareLatentAggregator`."""

    latent: Tensor              # [8 * hidden_dim + 8] = [264]
    type_embeddings: Tensor     # [8, hidden_dim] = [8, 32]
    presence_mask: Tensor       # [8] float32 in {0.0, 1.0}
    present_count: int


class TypeAwareLatentAggregator(nn.Module):
    """
    Aggregates per-type node embeddings into a fixed-dimensional patch latent
    via deterministic mean pooling in canonical node-type order plus a binary
    type-presence mask.

    Empty or missing node types are zero-padded and marked 0.0 in `presence_mask`
    so they never introduce NaNs.
    """

    def __init__(
        self,
        node_types: Sequence[str] = CANONICAL_ENTITY_TYPES,
        hidden_dim: int = 32,
    ):
        super().__init__()
        if not node_types:
            raise ValueError("node_types must be non-empty.")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}.")

        self.node_types: Tuple[str, ...] = tuple(node_types)
        self.hidden_dim: int = hidden_dim
        self.num_types: int = len(self.node_types)
        self.output_dim: int = self.num_types * self.hidden_dim + self.num_types

    def forward(
        self,
        emb_dict: Dict[str, Tensor],
        detach: bool = False,
    ) -> LatentAggregationOutput:
        if not isinstance(emb_dict, dict):
            raise TypeError(f"Expected Dict[str, Tensor], got {type(emb_dict)}.")

        # Determine reference device & dtype from any tensor in emb_dict
        ref_device = torch.device("cpu")
        ref_dtype = torch.float32
        for t in emb_dict.values():
            if isinstance(t, Tensor):
                ref_device = t.device
                ref_dtype = t.dtype
                break

        for ntype, emb in emb_dict.items():
            if not isinstance(emb, Tensor):
                raise TypeError(f"Expected Tensor for '{ntype}', got {type(emb)}.")
            if emb.ndim != 2 or emb.shape[1] != self.hidden_dim:
                raise ValueError(
                    f"Invalid embedding shape for '{ntype}': expected (*, {self.hidden_dim}), "
                    f"got {tuple(emb.shape)}."
                )
            if not torch.isfinite(emb).all():
                raise ValueError(f"Non-finite values detected in embedding for '{ntype}'.")

        pooled_list = []
        presence_vals = []

        for ntype in self.node_types:
            emb = emb_dict.get(ntype)
            if emb is not None and emb.shape[0] > 0:
                pooled = emb.mean(dim=0)
                pooled_list.append(pooled)
                presence_vals.append(1.0)
            else:
                pooled_list.append(
                    torch.zeros(self.hidden_dim, dtype=ref_dtype, device=ref_device)
                )
                presence_vals.append(0.0)

        type_embeddings = torch.stack(pooled_list, dim=0)  # [8, hidden_dim]
        presence_mask = torch.tensor(
            presence_vals, dtype=ref_dtype, device=ref_device
        )  # [8]
        latent = torch.cat(
            [type_embeddings.reshape(-1), presence_mask], dim=0
        )  # [8 * hidden_dim + 8]

        if detach:
            latent = latent.detach()
            type_embeddings = type_embeddings.detach()
            presence_mask = presence_mask.detach()

        if not torch.isfinite(latent).all():
            raise ValueError("Non-finite values produced in aggregated patch latent.")

        return LatentAggregationOutput(
            latent=latent,
            type_embeddings=type_embeddings,
            presence_mask=presence_mask,
            present_count=int(sum(1 for v in presence_vals if v > 0.5)),
        )

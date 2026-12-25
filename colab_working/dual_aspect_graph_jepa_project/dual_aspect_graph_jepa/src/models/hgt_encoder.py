"""
Heterogeneous Graph Transformer (HGTConv) Encoder & EMA Target Helper (Phase 4.2).

IMPORTANT ARCHITECTURAL LIMITATION:
Standard PyTorch Geometric `HGTConv` attends over `(src_type, relation_type, dst_type)`
metadata and does NOT consume our 45-dimensional continuous/categorical `edge_attr`
tensors (permissions, integrity levels, payload sizes, timestamps).
`edge_attr` tensors remain untouched on `HeteroData` for future edge-aware extensions.
"""

import copy
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv

from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES
from src.models.encoder_config import HeteroEncoderConfig
from src.models.input_projector import TypedInputProjector

MetadataType = Tuple[List[str], List[Tuple[str, str, str]]]


class HeteroHGTEncoder(nn.Module):
    """
    Multi-layer Heterogeneous Graph Transformer encoder operating over `HGTConv`
    with per-type residual connections, LayerNorm, GELU activation, and Dropout.

    Note: PyG's `HGTConv` only returns embeddings for node types that appear as
    destination types in `edge_index_dict`. For any node type with zero incoming
    edges (e.g., `Process` when reverse edges are omitted, or graphs with empty
    edge stores), this encoder preserves the node's representation via its
    residual skip path so all node types are always returned.
    """

    def __init__(self, metadata: MetadataType, config: HeteroEncoderConfig):
        super().__init__()
        config.validate()
        node_types, edge_types = metadata
        if not node_types:
            raise ValueError("Graph metadata must include at least one node type.")

        self.node_types = tuple(node_types)
        self.edge_types = tuple(edge_types)
        self.config = config

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(config.num_layers):
            self.convs.append(
                HGTConv(
                    in_channels=config.hidden_dim,
                    out_channels=config.hidden_dim,
                    metadata=(list(self.node_types), list(self.edge_types)),
                    heads=config.num_heads,
                )
            )
            layer_norms = nn.ModuleDict(
                {
                    ntype: nn.LayerNorm(config.hidden_dim)
                    if config.use_layer_norm
                    else nn.Identity()
                    for ntype in self.node_types
                }
            )
            self.norms.append(layer_norms)

        self.act = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], Tensor],
    ) -> Dict[str, Tensor]:
        h_dict = {ntype: x for ntype, x in x_dict.items()}

        # If there are no edge types or all edge stores are empty, skip HGTConv safely
        has_any_edges = any(ei.numel() > 0 for ei in edge_index_dict.values())

        for conv, norm_dict in zip(self.convs, self.norms):
            if has_any_edges and len(self.edge_types) > 0:
                conv_out = conv(h_dict, edge_index_dict)
            else:
                conv_out = {}

            next_h: Dict[str, Tensor] = {}
            for ntype, h_prev in h_dict.items():
                if h_prev.shape[0] == 0:
                    next_h[ntype] = h_prev
                    continue

                if ntype in conv_out and conv_out[ntype] is not None:
                    h_msg = self.dropout(self.act(conv_out[ntype]))
                    h_comb = (h_prev + h_msg) if self.config.use_residual else h_msg
                else:
                    # Preserve embeddings for source-only node types with no incoming edges
                    h_comb = h_prev

                next_h[ntype] = norm_dict[ntype](h_comb)
            h_dict = next_h

        return h_dict


class CyberHeteroGraphEncoder(nn.Module):
    """
    End-to-end Phase 4.2 encoder wrapper:
        `TypedInputProjector -> HeteroHGTEncoder`

    Accepts a PyTorch Geometric `HeteroData` object produced by the Phase 3/3.1
    pipeline and returns `{node_type: Tensor[num_nodes, hidden_dim]}` for all
    node types without mutating `data` or discarding `edge_attr`.
    """

    def __init__(
        self,
        metadata: MetadataType,
        config: HeteroEncoderConfig | None = None,
    ):
        super().__init__()
        self.config = config or HeteroEncoderConfig()
        self.config.validate()

        node_types, _ = metadata
        for ntype in node_types:
            if ntype not in CANONICAL_ENTITY_TYPES:
                raise ValueError(f"Non-canonical node type in metadata: '{ntype}'.")

        self.projector = TypedInputProjector(
            node_types=node_types,
            input_dim=self.config.input_dim,
            hidden_dim=self.config.hidden_dim,
            use_layer_norm=self.config.use_layer_norm,
        )
        self.hgt = HeteroHGTEncoder(metadata=metadata, config=self.config)

    def forward(self, data: HeteroData) -> Dict[str, Tensor]:
        if not isinstance(data, HeteroData):
            raise TypeError(f"Expected PyG HeteroData, got {type(data)}.")

        x_dict = {ntype: data[ntype].x for ntype in data.node_types}
        edge_index_dict = {
            etype: data[etype].edge_index
            for etype in data.edge_types
            if hasattr(data[etype], "edge_index")
        }

        projected = self.projector(x_dict)
        embeddings = self.hgt(projected, edge_index_dict)

        for ntype, emb in embeddings.items():
            if not torch.isfinite(emb).all():
                raise ValueError(f"Non-finite embedding produced for node type '{ntype}'.")

        return embeddings


def create_target_encoder(online_encoder: CyberHeteroGraphEncoder) -> CyberHeteroGraphEncoder:
    """
    Creates a frozen target encoder copy initialized identically to `online_encoder`
    for future JEPA EMA updates (no gradients, evaluation mode).
    """
    target_encoder = copy.deepcopy(online_encoder)
    target_encoder.eval()
    for param in target_encoder.parameters():
        param.requires_grad = False
    return target_encoder


@torch.no_grad()
def update_ema_target_encoder(
    online_encoder: CyberHeteroGraphEncoder,
    target_encoder: CyberHeteroGraphEncoder,
    tau: float | None = None,
) -> None:
    """
    Deterministically updates all target encoder parameters via EMA:
        target = tau * target + (1 - tau) * online
    """
    decay = online_encoder.config.ema_tau if tau is None else tau
    if not (0.0 <= decay < 1.0):
        raise ValueError(f"EMA tau must be in [0.0, 1.0), got {decay}.")

    for p_online, p_target in zip(online_encoder.parameters(), target_encoder.parameters()):
        p_target.data.mul_(decay).add_((1.0 - decay) * p_online.detach().data)

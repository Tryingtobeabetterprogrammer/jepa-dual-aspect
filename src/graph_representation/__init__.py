"""
Phase 3 Graph Representation & Heterogeneous Data Preparation Package.
Converts validated Phase 2 NetworkX behavior graphs into leakage-safe,
typed tensor representations and PyTorch Geometric HeteroData (when available).
"""

from src.graph_representation.feature_encoder import BehaviorFeatureEncoder
from src.graph_representation.hetero_converter import (
    HeterogeneousGraphBundle,
    HeterogeneousGraphConverter,
    is_pyg_available,
)
from src.graph_representation.validator import validate_hetero_bundle
from src.graph_representation.dataset import BehaviorGraphDataset
from src.graph_representation.reverse_edges import (
    ReverseEdgeBundle,
    build_reverse_message_passing_edges,
    validate_reverse_edge_bundle,
)

__all__ = [
    "BehaviorFeatureEncoder",
    "HeterogeneousGraphBundle",
    "HeterogeneousGraphConverter",
    "BehaviorGraphDataset",
    "ReverseEdgeBundle",
    "build_reverse_message_passing_edges",
    "is_pyg_available",
    "validate_hetero_bundle",
    "validate_reverse_edge_bundle",
]

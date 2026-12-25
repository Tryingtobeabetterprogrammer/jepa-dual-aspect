"""
Heterogeneous Graph Conversion Layer (Phase 3).

Converts a validated Phase 2 NetworkX MultiDiGraph (8 canonical entity types,
12 canonical relations) into a structured HeterogeneousGraphBundle containing:
- Typed node feature tensors (`x_dict`)
- Original ID mappings (`node_id_maps`, `idx_to_node_id`)
- Separated target labels (`node_labels_dict`, `edge_labels_dict`) with zero leakage
- Typed relation `edge_index_dict` and `edge_attr_dict`
- Full preserved non-tensor metadata (`node_metadata_dict`, `edge_metadata_dict`)
- Optional conversion to `torch_geometric.data.HeteroData` when compatible PyTorch/PyG
  packages are installed.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import networkx as nx
import numpy as np

from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES, validate_graph
from src.graph_representation.feature_encoder import BehaviorFeatureEncoder, _parse_timestamp

EdgeTypeTriplet = Tuple[str, str, str]


def is_pyg_available() -> bool:
    """Checks whether both PyTorch and PyTorch Geometric are safely importable."""
    try:
        import torch  # noqa: F401
        from torch_geometric.data import HeteroData  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass
class HeterogeneousGraphBundle:
    """
    Framework-independent heterogeneous graph representation aligned with PyG HeteroData.
    All numeric inputs (`x_dict`, `edge_attr_dict`) are strictly separated from labels.
    """

    node_types: List[str]
    edge_types: List[EdgeTypeTriplet]
    x_dict: Dict[str, np.ndarray]
    node_id_maps: Dict[str, Dict[str, int]]
    idx_to_node_id: Dict[str, List[str]]
    node_labels_dict: Dict[str, np.ndarray]
    node_metadata_dict: Dict[str, List[Dict[str, Any]]]
    feature_metadata: Dict[str, Any]
    edge_index_dict: Dict[EdgeTypeTriplet, np.ndarray]
    edge_attr_dict: Dict[EdgeTypeTriplet, np.ndarray]
    edge_labels_dict: Dict[EdgeTypeTriplet, Dict[str, np.ndarray]]
    edge_metadata_dict: Dict[EdgeTypeTriplet, List[Dict[str, Any]]]
    graph_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_pyg_heterodata(self, include_reverse_edges: bool = False) -> Any:
        """
        Converts this bundle into a PyTorch Geometric `HeteroData` object.
        Raises RuntimeError with guidance if PyTorch/PyG is not available.
        When `include_reverse_edges=True`, attaches distinguishable `rev_<REL>`
        message-passing edges via `reverse_edges.build_reverse_message_passing_edges`.
        """
        if not is_pyg_available():
            raise RuntimeError(
                "PyTorch and/or PyTorch Geometric are not installed in this environment. "
                "Use a compatible Python 3.11/3.12 environment with torch + torch_geometric "
                "to materialize HeteroData tensors."
            )

        if include_reverse_edges:
            from src.graph_representation.reverse_edges import build_reverse_message_passing_edges
            return build_reverse_message_passing_edges(self).to_pyg_heterodata()

        import torch
        from torch_geometric.data import HeteroData

        data = HeteroData()
        for ntype in self.node_types:
            data[ntype].x = torch.from_numpy(self.x_dict[ntype])
            data[ntype].y = torch.from_numpy(self.node_labels_dict[ntype])
            data[ntype].node_ids = self.idx_to_node_id[ntype]
            data[ntype].num_nodes = len(self.idx_to_node_id[ntype])

        for etype in self.edge_types:
            data[etype].edge_index = torch.from_numpy(self.edge_index_dict[etype])
            data[etype].edge_attr = torch.from_numpy(self.edge_attr_dict[etype])
            data[etype].y = torch.from_numpy(self.edge_labels_dict[etype]["is_suspicious"])
            data[etype].risk_score = torch.from_numpy(self.edge_labels_dict[etype]["risk_score"])

        return data


class HeterogeneousGraphConverter:
    """
    Deterministic converter from a validated Phase 2 NetworkX MultiDiGraph
    to a HeterogeneousGraphBundle (and PyG HeteroData when available).
    """

    def __init__(self, feature_encoder: Optional[BehaviorFeatureEncoder] = None):
        self.encoder = feature_encoder or BehaviorFeatureEncoder()

    @staticmethod
    def _earliest_timestamp(graph: nx.MultiDiGraph) -> Optional[datetime]:
        parsed = []
        for _, _, data in graph.edges(data=True):
            dt = _parse_timestamp(str(data.get("timestamp", "")))
            if dt is not None:
                parsed.append(dt)
        return min(parsed) if parsed else None

    def convert(
        self,
        graph: nx.MultiDiGraph,
        include_empty_canonical_types: bool = True,
    ) -> HeterogeneousGraphBundle:
        """
        Converts a validated NetworkX MultiDiGraph into a HeterogeneousGraphBundle.
        Deterministically sorts node IDs and edge records so identical inputs produce
        identical tensors and mappings.
        """
        validate_graph(graph)

        # 1. Group nodes by canonical entity type in deterministic sorted order
        grouped_nodes: Dict[str, List[str]] = {
            ntype: [] for ntype in CANONICAL_ENTITY_TYPES
        }
        for node_id, data in graph.nodes(data=True):
            ntype = data["node_type"]
            grouped_nodes[ntype].append(node_id)

        for ntype in grouped_nodes:
            grouped_nodes[ntype].sort()

        if include_empty_canonical_types:
            active_node_types = list(CANONICAL_ENTITY_TYPES)
        else:
            active_node_types = [t for t in CANONICAL_ENTITY_TYPES if grouped_nodes[t]]

        # 2. Build node ID mappings, input features (no labels!), separate node labels, and metadata
        x_dict: Dict[str, np.ndarray] = {}
        node_id_maps: Dict[str, Dict[str, int]] = {}
        idx_to_node_id: Dict[str, List[str]] = {}
        node_labels_dict: Dict[str, np.ndarray] = {}
        node_metadata_dict: Dict[str, List[Dict[str, Any]]] = {}

        for ntype in active_node_types:
            nids = grouped_nodes[ntype]
            idx_to_node_id[ntype] = list(nids)
            node_id_maps[ntype] = {nid: idx for idx, nid in enumerate(nids)}
            x_dict[ntype] = self.encoder.encode_node_features(graph, nids)

            labels = np.array(
                [1 if graph.nodes[nid].get("suspicion_count", 0) > 0 else 0 for nid in nids],
                dtype=np.int64,
            )
            node_labels_dict[ntype] = labels

            node_metadata_dict[ntype] = [
                {
                    "node_id": nid,
                    "node_type": ntype,
                    "entity_subtype": graph.nodes[nid].get("entity_subtype", ntype),
                    "observed_integrity_levels": list(
                        graph.nodes[nid].get("observed_integrity_levels", [])
                    ),
                    "observed_permissions": list(
                        graph.nodes[nid].get("observed_permissions", [])
                    ),
                    "actor_ids": list(graph.nodes[nid].get("actor_ids", [])),
                    "user_ids": list(graph.nodes[nid].get("user_ids", [])),
                    "device_ids": list(graph.nodes[nid].get("device_ids", [])),
                    "identity_types": list(graph.nodes[nid].get("identity_types", [])),
                    "process_id": graph.nodes[nid].get("process_id"),
                    "parent_process_id": graph.nodes[nid].get("parent_process_id"),
                    "suspicion_count": int(graph.nodes[nid].get("suspicion_count", 0)),
                }
                for nid in nids
            ]

        # 3. Group edges by (src_canonical_type, relation, dst_canonical_type)
        grouped_edges: Dict[EdgeTypeTriplet, List[Tuple[str, str, Dict[str, Any]]]] = {}
        for u, v, data in graph.edges(data=True):
            src_type = graph.nodes[u]["node_type"]
            dst_type = graph.nodes[v]["node_type"]
            rel = str(data["relation"])
            triplet = (src_type, rel, dst_type)
            grouped_edges.setdefault(triplet, []).append((u, v, dict(data)))

        # Sort triplets and edges within each triplet deterministically by timestamp, src, dst, action
        active_edge_types = sorted(grouped_edges.keys())
        ref_start = self._earliest_timestamp(graph)

        edge_index_dict: Dict[EdgeTypeTriplet, np.ndarray] = {}
        edge_attr_dict: Dict[EdgeTypeTriplet, np.ndarray] = {}
        edge_labels_dict: Dict[EdgeTypeTriplet, Dict[str, np.ndarray]] = {}
        edge_metadata_dict: Dict[EdgeTypeTriplet, List[Dict[str, Any]]] = {}

        for triplet in active_edge_types:
            src_type, _, dst_type = triplet
            records = sorted(
                grouped_edges[triplet],
                key=lambda item: (
                    str(item[2].get("timestamp", "")),
                    item[0],
                    item[1],
                    str(item[2].get("action", "")),
                    int(item[2].get("payload_bytes", 0)),
                ),
            )

            src_indices = [node_id_maps[src_type][u] for u, _, _ in records]
            dst_indices = [node_id_maps[dst_type][v] for _, v, _ in records]
            edge_index_dict[triplet] = np.array([src_indices, dst_indices], dtype=np.int64)

            raw_edge_dicts = [d for _, _, d in records]
            edge_attr_dict[triplet] = self.encoder.encode_edge_features(
                raw_edge_dicts, reference_start_time=ref_start
            )

            edge_labels_dict[triplet] = {
                "is_suspicious": np.array(
                    [int(d["is_suspicious"]) for d in raw_edge_dicts], dtype=np.int64
                ),
                "risk_score": np.array(
                    [float(d["risk_score"]) for d in raw_edge_dicts], dtype=np.float32
                ),
            }

            # Preserve all raw event/attribution/permission metadata without discarding anything
            edge_metadata_dict[triplet] = [
                {
                    "source_id": u,
                    "target_id": v,
                    "source_type": src_type,
                    "target_type": dst_type,
                    **d,
                }
                for u, v, d in records
            ]

        feature_metadata = {
            "node_feature_dim": len(self.encoder.node_feature_names),
            "node_feature_names": self.encoder.node_feature_names,
            "edge_feature_dim": len(self.encoder.edge_feature_names),
            "edge_feature_names": self.encoder.edge_feature_names,
            "excluded_label_fields": ["is_suspicious", "risk_score", "suspicion_count"],
        }

        graph_metadata = {
            "total_nodes": graph.number_of_nodes(),
            "total_edges": graph.number_of_edges(),
            "canonical_entity_types_count": len(active_node_types),
            "edge_triplet_types_count": len(active_edge_types),
            "earliest_timestamp": ref_start.strftime("%Y-%m-%d %H:%M:%S") if ref_start else None,
            "pyg_available": is_pyg_available(),
        }

        return HeterogeneousGraphBundle(
            node_types=active_node_types,
            edge_types=active_edge_types,
            x_dict=x_dict,
            node_id_maps=node_id_maps,
            idx_to_node_id=idx_to_node_id,
            node_labels_dict=node_labels_dict,
            node_metadata_dict=node_metadata_dict,
            feature_metadata=feature_metadata,
            edge_index_dict=edge_index_dict,
            edge_attr_dict=edge_attr_dict,
            edge_labels_dict=edge_labels_dict,
            edge_metadata_dict=edge_metadata_dict,
            graph_metadata=graph_metadata,
        )

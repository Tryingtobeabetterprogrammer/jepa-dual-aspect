"""
Automated Validation for Phase 3 Heterogeneous Graph Representations.
Verifies canonical types, relation triplets, tensor dtypes & shapes, bidirectional
ID mappings, metadata alignment, finite values, and structural label-leakage separation.
"""

from typing import Any, Dict, Set
import numpy as np

from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES, CONFIRMED_RELATIONS
from src.graph_representation.hetero_converter import HeterogeneousGraphBundle

REQUIRED_NODE_METADATA_FIELDS = (
    "node_id",
    "node_type",
    "entity_subtype",
    "observed_integrity_levels",
    "observed_permissions",
    "actor_ids",
    "user_ids",
    "device_ids",
    "identity_types",
    "suspicion_count",
)

REQUIRED_EDGE_METADATA_FIELDS = (
    "source_id",
    "target_id",
    "relation",
    "permissions",
    "integrity_level",
    "action",
    "timestamp",
    "event_category",
    "risk_score",
    "is_suspicious",
    "details",
    "actor_id",
    "user_id",
    "device_id",
    "process_id",
    "parent_process_id",
    "identity_type",
)


def _validate_node_group(
    bundle: HeterogeneousGraphBundle,
    ntype: str,
    expected_node_dim: int,
) -> int:
    if ntype not in CANONICAL_ENTITY_TYPES:
        raise ValueError(f"Non-canonical node type in bundle: {ntype!r}")

    for container_name, container in (
        ("x_dict", bundle.x_dict),
        ("node_labels_dict", bundle.node_labels_dict),
        ("idx_to_node_id", bundle.idx_to_node_id),
        ("node_id_maps", bundle.node_id_maps),
        ("node_metadata_dict", bundle.node_metadata_dict),
    ):
        if ntype not in container:
            raise ValueError(f"Missing node type '{ntype}' in {container_name}.")

    x = bundle.x_dict[ntype]
    y = bundle.node_labels_dict[ntype]
    nids = bundle.idx_to_node_id[ntype]
    id_map = bundle.node_id_maps[ntype]
    meta = bundle.node_metadata_dict[ntype]

    if not isinstance(x, np.ndarray) or x.dtype != np.float32:
        raise ValueError(
            f"Node features for '{ntype}' must be float32 ndarray, got {getattr(x, 'dtype', type(x))}."
        )
    if not isinstance(y, np.ndarray) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError(
            f"Node labels for '{ntype}' must be integer ndarray, got {getattr(y, 'dtype', type(y))}."
        )
    if x.ndim != 2 or x.shape[1] != expected_node_dim:
        raise ValueError(
            f"Node type '{ntype}' feature matrix shape {x.shape} does not match expected (*, {expected_node_dim})."
        )
    if y.ndim != 1 or x.shape[0] != len(nids) or len(meta) != len(nids) or len(y) != len(nids):
        raise ValueError(f"Inconsistent node counts for type '{ntype}'.")
    if len(id_map) != len(nids):
        raise ValueError(f"Node ID map size mismatch for type '{ntype}'.")
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite value (NaN or Inf) detected in node features for '{ntype}'.")

    # Bidirectional ID map and metadata alignment check
    for idx, nid in enumerate(nids):
        if not isinstance(nid, str) or nid.strip() == "":
            raise ValueError(f"Invalid node ID at {ntype}[{idx}]: {nid!r}")
        if id_map.get(nid) != idx:
            raise ValueError(
                f"Reverse mapping mismatch for '{ntype}': node_id_maps[{nid!r}]={id_map.get(nid)} != {idx}."
            )
        node_meta = meta[idx]
        missing_node_keys = [k for k in REQUIRED_NODE_METADATA_FIELDS if k not in node_meta]
        if missing_node_keys:
            raise ValueError(f"Node metadata for '{nid}' missing fields: {missing_node_keys}")
        if node_meta["node_id"] != nid or node_meta["node_type"] != ntype:
            raise ValueError(
                f"Node metadata alignment mismatch at {ntype}[{idx}]: {node_meta.get('node_id')!r} != {nid!r}."
            )

    return len(nids)


def _validate_edge_group(
    bundle: HeterogeneousGraphBundle,
    triplet: Any,
    expected_edge_dim: int,
    observed_relations: Set[str],
) -> int:
    if not isinstance(triplet, tuple) or len(triplet) != 3:
        raise ValueError(f"Invalid edge triplet: {triplet!r}")
    src_type, rel, dst_type = triplet

    if src_type not in bundle.node_types or dst_type not in bundle.node_types:
        raise ValueError(f"Triplet {triplet} references missing node type.")
    if rel not in CONFIRMED_RELATIONS:
        raise ValueError(f"Triplet {triplet} uses unconfirmed relation '{rel}'.")
    observed_relations.add(rel)

    for container_name, container in (
        ("edge_index_dict", bundle.edge_index_dict),
        ("edge_attr_dict", bundle.edge_attr_dict),
        ("edge_labels_dict", bundle.edge_labels_dict),
        ("edge_metadata_dict", bundle.edge_metadata_dict),
    ):
        if triplet not in container:
            raise ValueError(f"Missing edge triplet {triplet} in {container_name}.")

    edge_index = bundle.edge_index_dict[triplet]
    edge_attr = bundle.edge_attr_dict[triplet]
    labels = bundle.edge_labels_dict[triplet]
    meta_list = bundle.edge_metadata_dict[triplet]

    if not isinstance(edge_index, np.ndarray) or not np.issubdtype(edge_index.dtype, np.integer):
        raise ValueError(
            f"edge_index for {triplet} must have integer dtype, got {getattr(edge_index, 'dtype', type(edge_index))}."
        )
    if edge_index.dtype != np.int64:
        raise ValueError(f"edge_index for {triplet} must be int64, got {edge_index.dtype}.")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"Invalid edge_index shape {edge_index.shape} for {triplet}.")

    num_edges = edge_index.shape[1]
    if not isinstance(edge_attr, np.ndarray) or edge_attr.dtype != np.float32:
        raise ValueError(
            f"edge_attr for {triplet} must be float32 ndarray, got {getattr(edge_attr, 'dtype', type(edge_attr))}."
        )
    if edge_attr.shape != (num_edges, expected_edge_dim):
        raise ValueError(
            f"Edge attr shape {edge_attr.shape} != ({num_edges}, {expected_edge_dim}) for {triplet}."
        )
    if not np.isfinite(edge_attr).all():
        raise ValueError(f"Non-finite value (NaN or Inf) detected in edge_attr for {triplet}.")

    if "is_suspicious" not in labels or "risk_score" not in labels:
        raise ValueError(f"Edge labels for {triplet} must contain 'is_suspicious' and 'risk_score'.")
    y_susp = labels["is_suspicious"]
    y_risk = labels["risk_score"]
    if not isinstance(y_susp, np.ndarray) or not np.issubdtype(y_susp.dtype, np.integer):
        raise ValueError(f"Edge label 'is_suspicious' for {triplet} must have integer dtype.")
    if not isinstance(y_risk, np.ndarray) or not np.issubdtype(y_risk.dtype, np.floating):
        raise ValueError(f"Edge label 'risk_score' for {triplet} must have float dtype.")
    if len(y_susp) != num_edges or len(y_risk) != num_edges:
        raise ValueError(f"Edge label length mismatch for {triplet}.")
    if len(meta_list) != num_edges:
        raise ValueError(f"Edge metadata length mismatch for {triplet}.")

    src_nids = bundle.idx_to_node_id[src_type]
    dst_nids = bundle.idx_to_node_id[dst_type]
    if num_edges > 0:
        if edge_index[0].min() < 0 or edge_index[0].max() >= len(src_nids):
            raise ValueError(f"Source edge_index out of bounds for {triplet}.")
        if edge_index[1].min() < 0 or edge_index[1].max() >= len(dst_nids):
            raise ValueError(f"Target edge_index out of bounds for {triplet}.")

    # Row-by-row edge metadata alignment with edge_index and edge_labels
    for i, rec in enumerate(meta_list):
        missing_keys = [k for k in REQUIRED_EDGE_METADATA_FIELDS if k not in rec]
        if missing_keys:
            raise ValueError(f"Edge metadata for {triplet}[{i}] missing fields: {missing_keys}")
        expected_src_id = src_nids[int(edge_index[0, i])]
        expected_dst_id = dst_nids[int(edge_index[1, i])]
        if rec["source_id"] != expected_src_id or rec["target_id"] != expected_dst_id:
            raise ValueError(
                f"Edge metadata endpoint mismatch at {triplet}[{i}]: "
                f"({rec['source_id']}, {rec['target_id']}) != ({expected_src_id}, {expected_dst_id})."
            )
        if rec["relation"] != rel:
            raise ValueError(
                f"Edge metadata relation mismatch at {triplet}[{i}]: {rec['relation']!r} != {rel!r}."
            )
        if int(rec["is_suspicious"]) != int(y_susp[i]):
            raise ValueError(f"Edge label alignment mismatch for 'is_suspicious' at {triplet}[{i}].")
        if not np.isclose(float(rec["risk_score"]), float(y_risk[i]), atol=1e-6):
            raise ValueError(f"Edge label alignment mismatch for 'risk_score' at {triplet}[{i}].")

    return num_edges


def _validate_no_label_leakage(bundle: HeterogeneousGraphBundle) -> None:
    excluded = set(bundle.feature_metadata.get("excluded_label_fields", []))
    for required_excluded in ("is_suspicious", "risk_score", "suspicion_count"):
        if required_excluded not in excluded:
            raise ValueError(f"excluded_label_fields missing {required_excluded!r}.")
        if any(required_excluded in name for name in bundle.feature_metadata["node_feature_names"]):
            raise ValueError(f"Potential label leakage in node_feature_names: {required_excluded}")
        if any(required_excluded in name for name in bundle.feature_metadata["edge_feature_names"]):
            raise ValueError(f"Potential label leakage in edge_feature_names: {required_excluded}")

    # Structural check: ensure no feature column directly mirrors continuous risk_score
    # or multi-valued suspicion_count (binary one-hot columns like integrity:High can
    # legitimately correlate with binary labels in small template subsets).
    for ntype in bundle.node_types:
        x = bundle.x_dict[ntype]
        susp_counts = np.array(
            [float(m.get("suspicion_count", 0)) for m in bundle.node_metadata_dict[ntype]],
            dtype=np.float32,
        )
        if len(susp_counts) >= 2 and susp_counts.max() > 1.0:
            for col_idx in range(x.shape[1]):
                if np.allclose(x[:, col_idx], susp_counts, atol=1e-6):
                    raise ValueError(
                        f"Direct 'suspicion_count' leakage detected in {ntype} node feature column {col_idx}."
                    )

    for triplet in bundle.edge_types:
        ea = bundle.edge_attr_dict[triplet]
        y_risk = bundle.edge_labels_dict[triplet]["risk_score"].astype(np.float32)
        if len(y_risk) >= 3 and np.unique(y_risk).size > 2:
            for col_idx in range(ea.shape[1]):
                if np.allclose(ea[:, col_idx], y_risk, atol=1e-6):
                    raise ValueError(
                        f"Direct 'risk_score' leakage detected in {triplet} edge feature column {col_idx}."
                    )


def validate_hetero_bundle(bundle: HeterogeneousGraphBundle) -> Dict[str, Any]:
    """
    Validates a HeterogeneousGraphBundle for structural, numerical, alignment, and
    leakage-safety invariants. Raises ValueError on any violation.
    """
    if not bundle.node_types:
        raise ValueError("Bundle contains no node types.")

    expected_node_dim = bundle.feature_metadata["node_feature_dim"]
    expected_edge_dim = bundle.feature_metadata["edge_feature_dim"]
    if len(bundle.feature_metadata["node_feature_names"]) != expected_node_dim:
        raise ValueError("node_feature_names length does not match node_feature_dim.")
    if len(bundle.feature_metadata["edge_feature_names"]) != expected_edge_dim:
        raise ValueError("edge_feature_names length does not match edge_feature_dim.")

    total_nodes = sum(
        _validate_node_group(bundle, ntype, expected_node_dim)
        for ntype in bundle.node_types
    )

    observed_relations: Set[str] = set()
    total_edges = sum(
        _validate_edge_group(bundle, triplet, expected_edge_dim, observed_relations)
        for triplet in bundle.edge_types
    )

    _validate_no_label_leakage(bundle)

    return {
        "valid": True,
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "canonical_node_types": len(bundle.node_types),
        "edge_triplet_types": len(bundle.edge_types),
        "confirmed_relations_present": sorted(observed_relations),
        "node_feature_dim": expected_node_dim,
        "edge_feature_dim": expected_edge_dim,
    }

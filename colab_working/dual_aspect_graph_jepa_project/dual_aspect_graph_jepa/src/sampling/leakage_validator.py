"""
Leakage & Structural Integrity Validator for Phase 4.4 Sampling Results.
"""

from typing import TYPE_CHECKING, Any, Dict, Set, Tuple
import torch
from torch_geometric.data import HeteroData

if TYPE_CHECKING:
    from src.sampling.hetero_sampler import SamplingResult


def _validate_view_integrity(
    source_data: HeteroData,
    view_data: HeteroData,
    view_name: str,
    expected_node_ids: Dict[str, list[str]],
) -> None:
    """Validates node shapes, finiteness, edge bounds, edge_attr alignment, and label absence."""
    if not isinstance(view_data, HeteroData):
        raise TypeError(f"{view_name}_data must be HeteroData, got {type(view_data)}.")

    if set(view_data.node_types) != set(source_data.node_types):
        raise ValueError(
            f"{view_name}_data node_types mismatch: {view_data.node_types} != {source_data.node_types}."
        )

    for ntype in view_data.node_types:
        store = view_data[ntype]
        if not hasattr(store, "x"):
            raise ValueError(f"{view_name}_data[{ntype!r}] missing node feature tensor 'x'.")
        x = store.x
        src_x = source_data[ntype].x
        if x.ndim != 2 or x.shape[1] != src_x.shape[1]:
            raise ValueError(
                f"{view_name}_data[{ntype!r}].x feature dim mismatch: "
                f"expected (*, {src_x.shape[1]}), got {tuple(x.shape)}."
            )
        if not torch.isfinite(x).all():
            raise ValueError(f"Non-finite values in {view_name}_data[{ntype!r}].x.")
        if hasattr(store, "y"):
            raise ValueError(
                f"Label tensor 'y' leaked into {view_name}_data[{ntype!r}]."
            )
        if hasattr(store, "node_ids"):
            if list(store.node_ids) != expected_node_ids.get(ntype, []):
                raise ValueError(
                    f"{view_name}_data[{ntype!r}].node_ids does not match metadata."
                )
            if x.shape[0] != len(store.node_ids):
                raise ValueError(
                    f"{view_name}_data[{ntype!r}].x row count ({x.shape[0]}) != "
                    f"len(node_ids) ({len(store.node_ids)})."
                )

    for etype in view_data.edge_types:
        src_t, _, dst_t = etype
        estore = view_data[etype]
        if not hasattr(estore, "edge_index"):
            raise ValueError(f"{view_name}_data[{etype}] missing 'edge_index'.")
        ei = estore.edge_index
        if ei.ndim != 2 or ei.shape[0] != 2:
            raise ValueError(
                f"{view_name}_data[{etype}].edge_index invalid shape {tuple(ei.shape)}."
            )
        if hasattr(estore, "y") or hasattr(estore, "risk_score"):
            raise ValueError(
                f"Edge label/risk_score leaked into {view_name}_data[{etype}]."
            )

        num_edges = ei.shape[1]
        if num_edges > 0:
            n_src = view_data[src_t].x.shape[0]
            n_dst = view_data[dst_t].x.shape[0]
            if int(ei[0].min()) < 0 or int(ei[0].max()) >= n_src:
                raise ValueError(
                    f"{view_name}_data[{etype}] source index out of bounds [0, {n_src})."
                )
            if int(ei[1].min()) < 0 or int(ei[1].max()) >= n_dst:
                raise ValueError(
                    f"{view_name}_data[{etype}] target index out of bounds [0, {n_dst})."
                )

        if hasattr(source_data[etype], "edge_attr"):
            if not hasattr(estore, "edge_attr"):
                raise ValueError(f"{view_name}_data[{etype}] missing 'edge_attr'.")
            ea = estore.edge_attr
            src_ea = source_data[etype].edge_attr
            if ea.ndim != 2 or ea.shape[0] != num_edges or ea.shape[1] != src_ea.shape[1]:
                raise ValueError(
                    f"{view_name}_data[{etype}].edge_attr shape mismatch: "
                    f"expected ({num_edges}, {src_ea.shape[1]}), got {tuple(ea.shape)}."
                )
            if not torch.isfinite(ea).all():
                raise ValueError(f"Non-finite values in {view_name}_data[{etype}].edge_attr.")


def validate_sampling_result(
    source_data: HeteroData,
    result: "SamplingResult",
) -> Dict[str, Any]:
    """
    Independently verifies that a `SamplingResult` is leakage-safe and structurally valid.
    Raises ValueError on any leakage or structural inconsistency.
    """
    _validate_view_integrity(
        source_data, result.context_data, "context", result.context_node_ids
    )
    _validate_view_integrity(
        source_data, result.target_data, "target", result.target_node_ids
    )

    overlap_by_type: Dict[str, Set[str]] = {}
    for ntype in source_data.node_types:
        ctx_set = set(result.context_node_ids.get(ntype, []))
        tgt_set = set(result.target_node_ids.get(ntype, []))
        shared_expected = set(result.shared_anchor_ids.get(ntype, []))
        overlap = ctx_set.intersection(tgt_set)

        if not result.allow_shared_anchors and overlap:
            raise ValueError(
                f"Node leakage detected for '{ntype}': {sorted(overlap)} appear in both "
                "context and target views while allow_shared_anchors=False."
            )
        if result.allow_shared_anchors and overlap != shared_expected:
            raise ValueError(
                f"Shared anchor metadata mismatch for '{ntype}': "
                f"actual overlap={sorted(overlap)}, metadata={sorted(shared_expected)}."
            )
        overlap_by_type[ntype] = overlap

    # Verify reverse edges in each view do not reference non-existent or cross-boundary nodes
    for etype in source_data.edge_types:
        if hasattr(source_data[etype], "is_reverse_edge") and bool(source_data[etype].is_reverse_edge):
            for view_name, view_data in (
                ("context", result.context_data),
                ("target", result.target_data),
            ):
                if etype in view_data.edge_types:
                    ei = view_data[etype].edge_index
                    src_t, _, dst_t = etype
                    if ei.shape[1] > 0:
                        if int(ei[0].max()) >= view_data[src_t].x.shape[0]:
                            raise ValueError(f"Reverse edge {etype} out of bounds in {view_name}.")
                        if int(ei[1].max()) >= view_data[dst_t].x.shape[0]:
                            raise ValueError(f"Reverse edge {etype} out of bounds in {view_name}.")

    return {
        "valid": True,
        "disjoint": all(len(v) == 0 for v in overlap_by_type.values()),
        "total_context_nodes": sum(result.context_node_counts.values()),
        "total_target_nodes": sum(result.target_node_counts.values()),
        "total_context_edges": sum(result.context_edge_counts.values()),
        "total_target_edges": sum(result.target_edge_counts.values()),
        "cross_boundary_edge_count": result.cross_boundary_edge_count,
    }

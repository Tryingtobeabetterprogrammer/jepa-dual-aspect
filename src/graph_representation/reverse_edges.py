"""
Model-Level Reverse Message-Passing Edges for Phase 4 (`HGTConv`).

Design principles:
- Canonical Phase 2 relations (`SPAWNS`, `READS_FILE`, ..., `CALLS_API`) and their
  directed `edge_index_dict` remain completely untouched inside `base_bundle`.
- Reverse edges use explicit `rev_<RELATION>` names (`(dst_type, 'rev_' + rel, src_type)`)
  stored separately in `ReverseEdgeBundle`.
- Every reverse edge carries explicit metadata flags:
  `is_reverse_edge=True`, `is_observed_security_event=False`,
  `original_triplet=(src_type, rel, dst_type)`, and `original_edge_position=i`.
- This guarantees reverse edges can assist bidirectional message passing in `HGTConv`
  without ever being confused with observed security events or threat labels.
"""

from dataclasses import dataclass
from typing import Any, Dict, List
import numpy as np

from src.graph_ingestion.schema import CONFIRMED_RELATIONS
from src.graph_representation.hetero_converter import (
    EdgeTypeTriplet,
    HeterogeneousGraphBundle,
    is_pyg_available,
)

REVERSE_RELATION_PREFIX = "rev_"


@dataclass
class ReverseEdgeBundle:
    """
    Holds the unmodified `base_bundle` alongside optional model-level reverse edges
    for bidirectional heterogeneous message passing (e.g., PyG `HGTConv`).
    """

    base_bundle: HeterogeneousGraphBundle
    reverse_edge_types: List[EdgeTypeTriplet]
    reverse_edge_index_dict: Dict[EdgeTypeTriplet, np.ndarray]
    reverse_edge_attr_dict: Dict[EdgeTypeTriplet, np.ndarray]
    reverse_edge_metadata_dict: Dict[EdgeTypeTriplet, List[Dict[str, Any]]]

    def get_hgt_metadata(self):
        """Returns `(node_types, all_edge_types)` tuple formatted for `torch_geometric.nn.HGTConv`."""
        return (
            list(self.base_bundle.node_types),
            list(self.base_bundle.edge_types) + list(self.reverse_edge_types),
        )

    def to_pyg_heterodata(self) -> Any:
        """
        Materializes a PyG `HeteroData` containing both observed directed edges and
        distinguishable reverse message-passing edges (`is_reverse_edge=True`).
        """
        if not is_pyg_available():
            raise RuntimeError(
                "PyTorch and/or PyTorch Geometric are not installed in this environment. "
                "Use a compatible Python 3.11/3.12 environment with torch + torch_geometric."
            )

        import torch

        data = self.base_bundle.to_pyg_heterodata(include_reverse_edges=False)
        for rev_triplet in self.reverse_edge_types:
            data[rev_triplet].edge_index = torch.from_numpy(
                self.reverse_edge_index_dict[rev_triplet]
            )
            data[rev_triplet].edge_attr = torch.from_numpy(
                self.reverse_edge_attr_dict[rev_triplet]
            )
            data[rev_triplet].is_reverse_edge = True
        return data


def build_reverse_message_passing_edges(
    bundle: HeterogeneousGraphBundle,
) -> ReverseEdgeBundle:
    """
    Constructs optional reverse message-passing edges from an existing validated
    `HeterogeneousGraphBundle` without mutating any canonical edge tensors.
    """
    rev_edge_types: List[EdgeTypeTriplet] = []
    rev_edge_index_dict: Dict[EdgeTypeTriplet, np.ndarray] = {}
    rev_edge_attr_dict: Dict[EdgeTypeTriplet, np.ndarray] = {}
    rev_edge_metadata_dict: Dict[EdgeTypeTriplet, List[Dict[str, Any]]] = {}

    for orig_triplet in bundle.edge_types:
        src_type, rel, dst_type = orig_triplet
        rev_rel = f"{REVERSE_RELATION_PREFIX}{rel}"
        rev_triplet: EdgeTypeTriplet = (dst_type, rev_rel, src_type)

        orig_ei = bundle.edge_index_dict[orig_triplet]
        # Flip [src, dst] -> [dst, src]
        rev_ei = orig_ei[[1, 0], :].copy()
        rev_ea = bundle.edge_attr_dict[orig_triplet].copy()

        orig_meta = bundle.edge_metadata_dict[orig_triplet]
        rev_meta = [
            {
                "is_reverse_edge": True,
                "is_observed_security_event": False,
                "reverse_relation": rev_rel,
                "original_triplet": orig_triplet,
                "original_relation": rel,
                "original_edge_position": idx,
                "message_source_id": rec["target_id"],
                "message_target_id": rec["source_id"],
                "timestamp": rec["timestamp"],
            }
            for idx, rec in enumerate(orig_meta)
        ]

        rev_edge_types.append(rev_triplet)
        rev_edge_index_dict[rev_triplet] = rev_ei
        rev_edge_attr_dict[rev_triplet] = rev_ea
        rev_edge_metadata_dict[rev_triplet] = rev_meta

    return ReverseEdgeBundle(
        base_bundle=bundle,
        reverse_edge_types=rev_edge_types,
        reverse_edge_index_dict=rev_edge_index_dict,
        reverse_edge_attr_dict=rev_edge_attr_dict,
        reverse_edge_metadata_dict=rev_edge_metadata_dict,
    )


def validate_reverse_edge_bundle(rev_bundle: ReverseEdgeBundle) -> Dict[str, Any]:
    """
    Verifies that reverse edges accurately mirror original directed edges, remain
    explicitly distinguishable from observed security events, and preserve traceability.
    """
    base = rev_bundle.base_bundle
    if len(rev_bundle.reverse_edge_types) != len(base.edge_types):
        raise ValueError("Mismatch between original edge_types and reverse_edge_types counts.")

    total_reverse_edges = 0
    for rev_triplet in rev_bundle.reverse_edge_types:
        dst_type, rev_rel, src_type = rev_triplet
        if not rev_rel.startswith(REVERSE_RELATION_PREFIX):
            raise ValueError(f"Reverse relation '{rev_rel}' must start with '{REVERSE_RELATION_PREFIX}'.")
        orig_rel = rev_rel[len(REVERSE_RELATION_PREFIX):]
        if orig_rel not in CONFIRMED_RELATIONS:
            raise ValueError(f"Reverse relation '{rev_rel}' does not map to a confirmed relation.")

        orig_triplet = (src_type, orig_rel, dst_type)
        if orig_triplet not in base.edge_index_dict:
            raise ValueError(f"Original triplet {orig_triplet} missing from base_bundle.")

        orig_ei = base.edge_index_dict[orig_triplet]
        rev_ei = rev_bundle.reverse_edge_index_dict[rev_triplet]
        if rev_ei.dtype != np.int64 or rev_ei.shape != orig_ei.shape:
            raise ValueError(f"Reverse edge_index shape/dtype mismatch for {rev_triplet}.")
        if not np.array_equal(rev_ei[0], orig_ei[1]) or not np.array_equal(rev_ei[1], orig_ei[0]):
            raise ValueError(f"Reverse edge_index does not invert endpoints for {rev_triplet}.")

        rev_meta = rev_bundle.reverse_edge_metadata_dict[rev_triplet]
        if len(rev_meta) != rev_ei.shape[1]:
            raise ValueError(f"Reverse metadata length mismatch for {rev_triplet}.")

        for idx, rec in enumerate(rev_meta):
            if rec.get("is_reverse_edge") is not True or rec.get("is_observed_security_event") is not False:
                raise ValueError(f"Reverse edge {rev_triplet}[{idx}] missing required distinguishability flags.")
            if rec.get("original_triplet") != orig_triplet or rec.get("original_edge_position") != idx:
                raise ValueError(f"Reverse edge {rev_triplet}[{idx}] traceability mismatch.")

        total_reverse_edges += rev_ei.shape[1]

    return {
        "valid": True,
        "reverse_triplet_count": len(rev_bundle.reverse_edge_types),
        "total_reverse_edges": total_reverse_edges,
    }

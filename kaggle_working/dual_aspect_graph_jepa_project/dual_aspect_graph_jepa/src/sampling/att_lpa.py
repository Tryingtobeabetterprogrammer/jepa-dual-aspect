"""Feature-aware relation attention and label propagation for graph partitioning.

This deterministic Att-LPA variant uses edge features and endpoint similarity to
weight typed relations, then propagates community labels over weighted adjacency.
It is a transparent research implementation, not a reproduction of an external
paper's exact hyperparameterization.
"""

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Set, Tuple

import torch
from torch_geometric.data import HeteroData

NodeKey = Tuple[str, int]


@dataclass(frozen=True)
class AttLPAResult:
    context_nodes: Set[NodeKey]
    target_nodes: Set[NodeKey]
    communities: Dict[NodeKey, int]
    relation_attention: Dict[Tuple[str, str, str], float]
    fallback_used: bool


class AttentionGuidedLabelPropagation:
    """Partition a heterogeneous graph into disjoint context and target patches."""

    def __init__(self, iterations: int = 8):
        if iterations <= 0:
            raise ValueError("iterations must be positive")
        self.iterations = iterations

    def partition(self, data: HeteroData, *, target_count: int,
                  context_count: int, seed: int = 42) -> AttLPAResult:
        if target_count < 0 or context_count < 0:
            raise ValueError("patch node counts cannot be negative")
        node_keys: List[NodeKey] = [
            (ntype, idx)
            for ntype in data.node_types
            for idx in range(int(data[ntype].x.shape[0]))
        ]
        if target_count + context_count > len(node_keys):
            raise ValueError("context + target counts exceed graph node count")
        if not node_keys:
            return AttLPAResult(set(), set(), {}, {}, True)

        edge_types = list(data.edge_types)
        relation_logits: Dict[Tuple[str, str, str], float] = {}
        edge_rows = {}
        for edge_type in edge_types:
            store = data[edge_type]
            edge_index = getattr(store, "edge_index", None)
            if edge_index is None or edge_index.numel() == 0:
                continue
            count = int(edge_index.shape[1])
            relation_logits[edge_type] = math.log1p(count)
            edge_rows[edge_type] = edge_index

        if relation_logits:
            peak = max(relation_logits.values())
            exps = {key: math.exp(value - peak) for key, value in relation_logits.items()}
            denom = sum(exps.values())
            relation_attention = {key: value / denom for key, value in exps.items()}
        else:
            relation_attention = {}

        adjacency: Dict[NodeKey, Dict[NodeKey, float]] = {key: {} for key in node_keys}
        for edge_type, edge_index in edge_rows.items():
            src_type, _, dst_type = edge_type
            src_x = data[src_type].x
            dst_x = data[dst_type].x
            eattr = getattr(data[edge_type], "edge_attr", None)
            rel_weight = relation_attention[edge_type]
            for edge_idx, (src_idx, dst_idx) in enumerate(edge_index.t().tolist()):
                src_idx, dst_idx = int(src_idx), int(dst_idx)
                src, dst = (src_type, src_idx), (dst_type, dst_idx)
                cosine = torch.nn.functional.cosine_similarity(
                    src_x[src_idx].float().view(1, -1),
                    dst_x[dst_idx].float().view(1, -1), dim=1,
                ).item()
                edge_factor = 0.5 + 0.5 * max(-1.0, min(1.0, cosine))
                if eattr is not None and eattr.numel():
                    # Bounded modulation from edge attributes only; labels are absent.
                    attr_factor = 0.5 + float(torch.sigmoid(eattr[edge_idx].float().mean()).item())
                else:
                    attr_factor = 1.0
                weight = max(1e-9, rel_weight * edge_factor * attr_factor)
                adjacency[src][dst] = adjacency[src].get(dst, 0.0) + weight
                adjacency[dst][src] = adjacency[dst].get(src, 0.0) + weight

        communities = self._propagate(node_keys, adjacency, seed)
        mass: Dict[int, float] = {}
        for node, community in communities.items():
            mass[community] = mass.get(community, 0.0) + sum(adjacency[node].values())
        ordered_communities = sorted(
            mass, key=lambda label: (-mass[label], label)
        )
        rng = random.Random(seed)
        weighted_degree = {node: sum(adjacency[node].values()) for node in node_keys}

        target: Set[NodeKey] = set()
        target_order: List[NodeKey] = []
        for label in ordered_communities:
            group = [n for n in node_keys if communities[n] == label]
            group.sort(key=lambda n: (-weighted_degree[n], n))
            target_order.extend(group)
        if not relation_attention:
            rng.shuffle(target_order)
        target.update(target_order[:target_count])

        remaining = [n for n in node_keys if n not in target]
        remaining.sort(key=lambda n: (-weighted_degree[n], communities[n], n))
        if not relation_attention:
            rng.shuffle(remaining)
        context = set(remaining[:context_count])
        return AttLPAResult(
            context_nodes=context,
            target_nodes=target,
            communities=communities,
            relation_attention=relation_attention,
            fallback_used=not bool(relation_attention),
        )

    def _propagate(self, node_keys, adjacency, seed):
        labels = {node: idx for idx, node in enumerate(sorted(node_keys))}
        rng = random.Random(seed)
        for _ in range(self.iterations):
            order = list(node_keys)
            rng.shuffle(order)
            changed = False
            for node in order:
                neighbor_weights: Dict[int, float] = {}
                for neighbor, weight in adjacency[node].items():
                    label = labels[neighbor]
                    neighbor_weights[label] = neighbor_weights.get(label, 0.0) + weight
                if not neighbor_weights:
                    continue
                best = min(neighbor_weights, key=lambda lab: (-neighbor_weights[lab], lab))
                if labels[node] != best:
                    labels[node] = best
                    changed = True
            if not changed:
                break
        return labels

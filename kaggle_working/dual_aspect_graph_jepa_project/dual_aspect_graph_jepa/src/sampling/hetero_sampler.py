"""
Phase 4.4 — Heterogeneous Graph Sampling and Leakage-Safe Context/Target Patch Selection.

Generates reproducible, independent Context and Target `HeteroData` views from a source
PyG `HeteroData` graph while preventing node, edge, feature, label, and reverse-edge leakage.
"""

from collections import deque
from dataclasses import dataclass, field
import random
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from torch_geometric.data import HeteroData

from src.sampling.leakage_validator import validate_sampling_result
from src.sampling.att_lpa import AttentionGuidedLabelPropagation
from src.sampling.sampler_config import InsufficientGraphError, SamplingConfig

EdgeTypeTriplet = Tuple[str, str, str]
GlobalNodeKey = Tuple[str, int]  # (node_type, local_idx_in_source)


@dataclass
class SamplingResult:
    """Structured output of `HeteroGraphSampler.sample()` with full auditability."""

    status: str
    context_data: HeteroData
    target_data: HeteroData
    seed: int
    strategy: str
    allow_shared_anchors: bool
    context_node_counts: Dict[str, int]
    target_node_counts: Dict[str, int]
    context_edge_counts: Dict[EdgeTypeTriplet, int]
    target_edge_counts: Dict[EdgeTypeTriplet, int]
    context_node_ids: Dict[str, List[str]]
    target_node_ids: Dict[str, List[str]]
    shared_anchor_ids: Dict[str, List[str]]
    excluded_node_ids: Dict[str, List[str]]
    cross_boundary_edge_count: int
    dropped_edge_count: int
    connectivity_stats: Dict[str, Any]
    satisfied_constraints: bool
    fallback_used: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    leakage_check_passed: bool = False


class HeteroGraphSampler:
    """
    Leakage-safe heterogeneous graph sampler for Context/Target JEPA patch selection.

    Guarantees:
    - Does not mutate `source_data`.
    - Does not touch global Python, NumPy, or PyTorch RNG state.
    - Never reads node or edge labels (`y`, `risk_score`) during selection.
    - Enforces `context_nodes ∩ target_nodes = ∅` by default (`allow_shared_anchors=False`).
    - Filters all edges (including `rev_*` reverse edges) by induced subgraph membership.
    """

    def __init__(self, config: Optional[SamplingConfig] = None):
        self.config = config or SamplingConfig()
        self.config.validate()

    # ------------------------------------------------------------------
    # Source inspection helpers (read-only, label-blind)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_source_node_ids(source_data: HeteroData) -> Dict[str, List[str]]:
        """Extracts original string node IDs or synthesizes deterministic fallback IDs."""
        node_ids: Dict[str, List[str]] = {}
        for ntype in source_data.node_types:
            store = source_data[ntype]
            if not hasattr(store, "x"):
                raise ValueError(f"Source HeteroData[{ntype!r}] missing 'x' tensor.")
            n = int(store.x.shape[0])
            if hasattr(store, "node_ids") and len(store.node_ids) == n:
                node_ids[ntype] = [str(nid) for nid in store.node_ids]
            else:
                node_ids[ntype] = [f"{ntype}:{i}" for i in range(n)]
        return node_ids

    @staticmethod
    def _build_undirected_adjacency(
        source_data: HeteroData,
        all_nodes: List[GlobalNodeKey],
    ) -> Dict[GlobalNodeKey, List[GlobalNodeKey]]:
        """Builds deterministic sorted undirected adjacency over `(ntype, idx)` keys."""
        adj_sets: Dict[GlobalNodeKey, Set[GlobalNodeKey]] = {k: set() for k in all_nodes}
        for etype in source_data.edge_types:
            src_t, _, dst_t = etype
            estore = source_data[etype]
            if not hasattr(estore, "edge_index") or estore.edge_index.numel() == 0:
                continue
            ei = estore.edge_index
            src_list = ei[0].tolist()
            dst_list = ei[1].tolist()
            for u_idx, v_idx in zip(src_list, dst_list):
                u_key = (src_t, int(u_idx))
                v_key = (dst_t, int(v_idx))
                if u_key in adj_sets and v_key in adj_sets and u_key != v_key:
                    adj_sets[u_key].add(v_key)
                    adj_sets[v_key].add(u_key)
        return {k: sorted(v) for k, v in adj_sets.items()}

    def _compute_quotas(self, total_nodes: int) -> Tuple[int, int, bool, List[str]]:
        """
        Computes `(target_quota, context_quota, satisfied_constraints, warnings)`
        for a graph with `total_nodes` nodes.
        """
        warnings: List[str] = []
        if total_nodes == 0:
            return 0, 0, False, ["Source graph has 0 nodes."]

        if total_nodes < (self.config.min_context_nodes + self.config.min_target_nodes):
            msg = (
                f"Graph has only {total_nodes} node(s), fewer than "
                f"min_context_nodes ({self.config.min_context_nodes}) + "
                f"min_target_nodes ({self.config.min_target_nodes})."
            )
            if self.config.strict_min_nodes:
                raise InsufficientGraphError(msg)
            warnings.append(msg)
            if total_nodes == 1:
                # Assign the single node to context (or target if min_context_nodes == 0)
                if self.config.min_context_nodes > 0:
                    return 0, 1, False, warnings
                return 1, 0, False, warnings
            # Split proportionally when >= 2 nodes
            tgt_q = max(1, min(total_nodes - 1, round(total_nodes * self.config.target_ratio)))
            ctx_q = total_nodes - tgt_q
            return tgt_q, ctx_q, False, warnings

        tgt_q = max(self.config.min_target_nodes, round(total_nodes * self.config.target_ratio))
        ctx_q = max(self.config.min_context_nodes, round(total_nodes * self.config.context_ratio))

        if self.config.max_target_nodes is not None:
            tgt_q = min(tgt_q, self.config.max_target_nodes)
        if self.config.max_context_nodes is not None:
            ctx_q = min(ctx_q, self.config.max_context_nodes)

        satisfied = True
        if not self.config.allow_shared_anchors and (tgt_q + ctx_q > total_nodes):
            # Shrink proportionally while keeping minimums
            excess = (tgt_q + ctx_q) - total_nodes
            reduce_ctx = min(excess, max(0, ctx_q - self.config.min_context_nodes))
            ctx_q -= reduce_ctx
            excess -= reduce_ctx
            if excess > 0:
                reduce_tgt = min(excess, max(0, tgt_q - self.config.min_target_nodes))
                tgt_q -= reduce_tgt
                excess -= reduce_tgt
            if excess > 0:
                satisfied = False
                warnings.append("Could not fit requested quotas without exceeding total_nodes.")

        if tgt_q < self.config.min_target_nodes or ctx_q < self.config.min_context_nodes:
            satisfied = False
            warnings.append("Adjusted quotas fell below configured minimums.")

        return tgt_q, ctx_q, satisfied, warnings

    # ------------------------------------------------------------------
    # Node Selection Strategies (using local RNG only)
    # ------------------------------------------------------------------

    @staticmethod
    def _bfs_select(
        quota: int,
        candidate_pool: Set[GlobalNodeKey],
        adj: Dict[GlobalNodeKey, List[GlobalNodeKey]],
        rng: random.Random,
        prefer_connected: bool,
    ) -> Tuple[Set[GlobalNodeKey], bool]:
        """
        Selects up to `quota` nodes from `candidate_pool` using BFS expansion.
        Returns `(selected_set, jumped_components)`.
        """
        if quota <= 0 or not candidate_pool:
            return set(), False

        ordered_pool = sorted(candidate_pool)
        selected: Set[GlobalNodeKey] = set()
        jumped = False

        # Prefer nodes that have at least one neighbor in candidate_pool as seeds
        connected_seeds = [
            n for n in ordered_pool if any(nbr in candidate_pool for nbr in adj.get(n, []))
        ]
        seed_pool = connected_seeds if (prefer_connected and connected_seeds) else ordered_pool

        first_pass = True
        while len(selected) < quota and len(selected) < len(candidate_pool):
            remaining = [n for n in ordered_pool if n not in selected]
            if not remaining:
                break
            if not first_pass:
                jumped = True
            first_pass = False

            avail_seeds = [n for n in seed_pool if n not in selected]
            start = rng.choice(avail_seeds if avail_seeds else remaining)

            if not prefer_connected:
                selected.add(start)
                continue

            queue: deque[GlobalNodeKey] = deque([start])
            selected.add(start)
            while queue and len(selected) < quota:
                curr = queue.popleft()
                neighbors = [
                    nbr for nbr in adj.get(curr, [])
                    if nbr in candidate_pool and nbr not in selected
                ]
                rng.shuffle(neighbors)
                for nbr in neighbors:
                    if len(selected) >= quota:
                        break
                    selected.add(nbr)
                    queue.append(nbr)

        return selected, jumped

    def _select_nodes(
        self,
        source_data: HeteroData,
        all_nodes: List[GlobalNodeKey],
        adj: Dict[GlobalNodeKey, List[GlobalNodeKey]],
        tgt_quota: int,
        ctx_quota: int,
        rng: random.Random,
    ) -> Tuple[Set[GlobalNodeKey], Set[GlobalNodeKey], Set[GlobalNodeKey], Optional[str]]:
        """Selects `(context_nodes, target_nodes, shared_anchors, fallback_used)`."""
        fallback_used: Optional[str] = None
        pool = set(all_nodes)

        if self.config.strategy == "att_lpa":
            partition = AttentionGuidedLabelPropagation().partition(
                source_data,
                target_count=tgt_quota,
                context_count=ctx_quota,
                seed=self.config.seed,
            )
            context_nodes = partition.context_nodes
            target_nodes = partition.target_nodes
            if partition.fallback_used:
                fallback_used = "att_lpa_no_edges_random_fallback"

        elif self.config.strategy == "connectivity_bfs":
            target_nodes, tgt_jumped = self._bfs_select(
                tgt_quota, pool, adj, rng, self.config.prefer_connected
            )
            remaining_pool = pool - target_nodes
            context_nodes, ctx_jumped = self._bfs_select(
                ctx_quota, remaining_pool, adj, rng, self.config.prefer_connected
            )
            if tgt_jumped or ctx_jumped:
                fallback_used = "multi_component_jump"

        elif self.config.strategy == "stratified_random":
            # Allocate per-type proportionally while respecting disjointness
            target_nodes = set()
            context_nodes = set()
            by_type: Dict[str, List[GlobalNodeKey]] = {}
            for k in all_nodes:
                by_type.setdefault(k[0], []).append(k)

            total = len(all_nodes)
            for ntype in sorted(by_type.keys()):
                items = list(by_type[ntype])
                rng.shuffle(items)
                t_cnt = min(len(items), round(len(items) * (tgt_quota / max(1, total))))
                c_cnt = min(len(items) - t_cnt, round(len(items) * (ctx_quota / max(1, total))))
                target_nodes.update(items[:t_cnt])
                context_nodes.update(items[t_cnt : t_cnt + c_cnt])

            # Top up if rounding undershot quotas
            rem = sorted(pool - target_nodes - context_nodes)
            rng.shuffle(rem)
            while len(target_nodes) < tgt_quota and rem:
                target_nodes.add(rem.pop())
            while len(context_nodes) < ctx_quota and rem:
                context_nodes.add(rem.pop())

        else:  # random_node
            shuffled = list(all_nodes)
            rng.shuffle(shuffled)
            target_nodes = set(shuffled[:tgt_quota])
            context_nodes = set(shuffled[tgt_quota : tgt_quota + ctx_quota])

        shared_anchors: Set[GlobalNodeKey] = set()
        if self.config.allow_shared_anchors and self.config.max_shared_anchors > 0:
            # Select boundary/hub context nodes as shared anchors (never leaks target-only edges/labels)
            candidates = sorted(context_nodes)
            if candidates:
                k = min(self.config.max_shared_anchors, len(candidates))
                shared_anchors = set(rng.sample(candidates, k))
                target_nodes = target_nodes.union(shared_anchors)

        return context_nodes, target_nodes, shared_anchors, fallback_used

    # ------------------------------------------------------------------
    # Induced Subgraph View Construction (non-mutating, label-free)
    # ------------------------------------------------------------------

    @staticmethod
    def _build_induced_view(
        source_data: HeteroData,
        source_node_ids: Dict[str, List[str]],
        selected_nodes: Set[GlobalNodeKey],
    ) -> Tuple[HeteroData, Dict[str, List[str]], Dict[str, int], Dict[EdgeTypeTriplet, int]]:
        """
        Constructs an independent, label-free `HeteroData` induced by `selected_nodes`.
        Preserves canonical node types, feature dimensions, edge_attr alignment, and reverse flags.
        """
        view = HeteroData()
        selected_by_type: Dict[str, List[int]] = {nt: [] for nt in source_data.node_types}
        for ntype, idx in sorted(selected_nodes):
            selected_by_type[ntype].append(idx)

        local_maps: Dict[str, Dict[int, int]] = {}
        view_node_ids: Dict[str, List[str]] = {}
        node_counts: Dict[str, int] = {}

        for ntype in source_data.node_types:
            indices = selected_by_type[ntype]
            src_x = source_data[ntype].x
            feat_dim = int(src_x.shape[1])
            if indices:
                idx_tensor = torch.tensor(indices, dtype=torch.long)
                view[ntype].x = src_x[idx_tensor].clone()
            else:
                view[ntype].x = torch.empty((0, feat_dim), dtype=src_x.dtype)

            local_maps[ntype] = {old_i: new_i for new_i, old_i in enumerate(indices)}
            orig_ids = source_node_ids[ntype]
            view_node_ids[ntype] = [orig_ids[i] for i in indices]
            view[ntype].node_ids = list(view_node_ids[ntype])
            view[ntype].num_nodes = len(indices)
            node_counts[ntype] = len(indices)

        edge_counts: Dict[EdgeTypeTriplet, int] = {}
        for etype in source_data.edge_types:
            src_t, _, dst_t = etype
            estore = source_data[etype]
            src_map = local_maps[src_t]
            dst_map = local_maps[dst_t]

            if hasattr(estore, "edge_index") and estore.edge_index.numel() > 0:
                ei = estore.edge_index
                keep_mask: List[bool] = []
                new_src: List[int] = []
                new_dst: List[int] = []
                for u_old, v_old in zip(ei[0].tolist(), ei[1].tolist()):
                    if u_old in src_map and v_old in dst_map:
                        keep_mask.append(True)
                        new_src.append(src_map[u_old])
                        new_dst.append(dst_map[v_old])
                    else:
                        keep_mask.append(False)

                if new_src:
                    view[etype].edge_index = torch.tensor(
                        [new_src, new_dst], dtype=ei.dtype
                    )
                else:
                    view[etype].edge_index = torch.empty((2, 0), dtype=ei.dtype)

                if hasattr(estore, "edge_attr"):
                    mask_tensor = torch.tensor(keep_mask, dtype=torch.bool)
                    view[etype].edge_attr = estore.edge_attr[mask_tensor].clone()
                edge_counts[etype] = len(new_src)
            else:
                ei_dtype = estore.edge_index.dtype if hasattr(estore, "edge_index") else torch.long
                view[etype].edge_index = torch.empty((2, 0), dtype=ei_dtype)
                if hasattr(estore, "edge_attr"):
                    ea = estore.edge_attr
                    view[etype].edge_attr = torch.empty((0, ea.shape[1]), dtype=ea.dtype)
                edge_counts[etype] = 0

            if hasattr(estore, "is_reverse_edge"):
                view[etype].is_reverse_edge = bool(estore.is_reverse_edge)

        return view, view_node_ids, node_counts, edge_counts

    # ------------------------------------------------------------------
    # Connectivity & Boundary Statistics
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_connectivity_stats(
        nodes: Set[GlobalNodeKey],
        adj: Dict[GlobalNodeKey, List[GlobalNodeKey]],
        prefix: str,
    ) -> Dict[str, int]:
        if not nodes:
            return {
                f"{prefix}_connected_components": 0,
                f"{prefix}_isolated_nodes": 0,
                f"{prefix}_internal_undirected_edges": 0,
            }
        visited: Set[GlobalNodeKey] = set()
        components = 0
        isolated = 0
        internal_edges_twice = 0

        for start in sorted(nodes):
            nbrs_in = [nbr for nbr in adj.get(start, []) if nbr in nodes]
            internal_edges_twice += len(nbrs_in)
            if not nbrs_in:
                isolated += 1
            if start in visited:
                continue
            components += 1
            q: deque[GlobalNodeKey] = deque([start])
            visited.add(start)
            while q:
                curr = q.popleft()
                for nbr in adj.get(curr, []):
                    if nbr in nodes and nbr not in visited:
                        visited.add(nbr)
                        q.append(nbr)

        return {
            f"{prefix}_connected_components": components,
            f"{prefix}_isolated_nodes": isolated,
            f"{prefix}_internal_undirected_edges": internal_edges_twice // 2,
        }

    # ------------------------------------------------------------------
    # Public Sample API
    # ------------------------------------------------------------------

    def sample(self, source_data: HeteroData) -> SamplingResult:
        """
        Samples independent, leakage-safe Context and Target `HeteroData` views
        from `source_data` using a local deterministic RNG.
        """
        if not isinstance(source_data, HeteroData):
            raise TypeError(f"Expected PyG HeteroData, got {type(source_data)}.")

        rng = random.Random(self.config.seed)
        source_node_ids = self._extract_source_node_ids(source_data)

        all_nodes: List[GlobalNodeKey] = []
        for ntype in source_data.node_types:
            for i in range(int(source_data[ntype].x.shape[0])):
                all_nodes.append((ntype, i))

        total_nodes = len(all_nodes)
        adj = self._build_undirected_adjacency(source_data, all_nodes)
        tgt_quota, ctx_quota, satisfied, warnings = self._compute_quotas(total_nodes)

        if total_nodes == 0:
            ctx_view, ctx_ids, ctx_nc, ctx_ec = self._build_induced_view(
                source_data, source_node_ids, set()
            )
            tgt_view, tgt_ids, tgt_nc, tgt_ec = self._build_induced_view(
                source_data, source_node_ids, set()
            )
            result = SamplingResult(
                status="empty_graph",
                context_data=ctx_view,
                target_data=tgt_view,
                seed=self.config.seed,
                strategy=self.config.strategy,
                allow_shared_anchors=self.config.allow_shared_anchors,
                context_node_counts=ctx_nc,
                target_node_counts=tgt_nc,
                context_edge_counts=ctx_ec,
                target_edge_counts=tgt_ec,
                context_node_ids=ctx_ids,
                target_node_ids=tgt_ids,
                shared_anchor_ids={nt: [] for nt in source_data.node_types},
                excluded_node_ids={nt: [] for nt in source_data.node_types},
                cross_boundary_edge_count=0,
                dropped_edge_count=0,
                connectivity_stats={},
                satisfied_constraints=False,
                fallback_used=None,
                warnings=warnings,
                leakage_check_passed=False,
            )
            validate_sampling_result(source_data, result)
            result.leakage_check_passed = True
            return result

        ctx_nodes, tgt_nodes, shared_anchors, fallback_used = self._select_nodes(
            source_data, all_nodes, adj, tgt_quota, ctx_quota, rng
        )

        ctx_view, ctx_ids, ctx_nc, ctx_ec = self._build_induced_view(
            source_data, source_node_ids, ctx_nodes
        )
        tgt_view, tgt_ids, tgt_nc, tgt_ec = self._build_induced_view(
            source_data, source_node_ids, tgt_nodes
        )

        shared_anchor_ids: Dict[str, List[str]] = {nt: [] for nt in source_data.node_types}
        for ntype, idx in sorted(shared_anchors):
            shared_anchor_ids[ntype].append(source_node_ids[ntype][idx])

        excluded_set = set(all_nodes) - ctx_nodes - tgt_nodes
        excluded_node_ids: Dict[str, List[str]] = {nt: [] for nt in source_data.node_types}
        for ntype, idx in sorted(excluded_set):
            excluded_node_ids[ntype].append(source_node_ids[ntype][idx])

        # Count cross-boundary and dropped edges
        ctx_only = ctx_nodes - shared_anchors
        tgt_only = tgt_nodes - shared_anchors
        cross_boundary = 0
        total_source_edges = 0
        for etype in source_data.edge_types:
            src_t, _, dst_t = etype
            estore = source_data[etype]
            if not hasattr(estore, "edge_index") or estore.edge_index.numel() == 0:
                continue
            ei = estore.edge_index
            total_source_edges += ei.shape[1]
            for u_idx, v_idx in zip(ei[0].tolist(), ei[1].tolist()):
                u_key = (src_t, int(u_idx))
                v_key = (dst_t, int(v_idx))
                if (u_key in ctx_only and v_key in tgt_only) or (
                    u_key in tgt_only and v_key in ctx_only
                ):
                    cross_boundary += 1

        kept_edges = sum(ctx_ec.values()) + sum(tgt_ec.values())
        dropped_edges = max(0, total_source_edges - kept_edges)

        if total_source_edges == 0:
            warnings.append("Source graph contains zero edges.")

        conn_stats = {}
        conn_stats.update(self._compute_connectivity_stats(ctx_nodes, adj, "context"))
        conn_stats.update(self._compute_connectivity_stats(tgt_nodes, adj, "target"))

        status = "success" if satisfied else "partial_small_graph"

        result = SamplingResult(
            status=status,
            context_data=ctx_view,
            target_data=tgt_view,
            seed=self.config.seed,
            strategy=self.config.strategy,
            allow_shared_anchors=self.config.allow_shared_anchors,
            context_node_counts=ctx_nc,
            target_node_counts=tgt_nc,
            context_edge_counts=ctx_ec,
            target_edge_counts=tgt_ec,
            context_node_ids=ctx_ids,
            target_node_ids=tgt_ids,
            shared_anchor_ids=shared_anchor_ids,
            excluded_node_ids=excluded_node_ids,
            cross_boundary_edge_count=cross_boundary,
            dropped_edge_count=dropped_edges,
            connectivity_stats=conn_stats,
            satisfied_constraints=satisfied,
            fallback_used=fallback_used,
            warnings=warnings,
            leakage_check_passed=False,
        )

        validate_sampling_result(source_data, result)
        result.leakage_check_passed = True
        return result

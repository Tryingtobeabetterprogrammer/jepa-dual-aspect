# Phase 4.4 — Heterogeneous Graph Sampling and Context/Target Selection

**Project:** Dual-Aspect Graph-JEPA — Privacy-preserving, resilience-oriented Zero Trust control plane for Industry 5.0 cyber-physical systems.

**Phase status:** Complete

---

## 1. Sampling Architecture

Phase 4.4 adds `src/sampling/` to generate independent, leakage-safe Context and Target `HeteroData` views from a source PyG `HeteroData` graph without modifying the source graph or any completed Phase 2–4.3 modules.

- [`src/sampling/sampler_config.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/sampling/sampler_config.py): `SamplingConfig`, `VALID_SAMPLING_STRATEGIES`, `InsufficientGraphError`
- [`src/sampling/hetero_sampler.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/sampling/hetero_sampler.py): `HeteroGraphSampler`, `SamplingResult`
- [`src/sampling/leakage_validator.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/sampling/leakage_validator.py): `validate_sampling_result`
- [`src/sampling/__init__.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/sampling/__init__.py): package exports

## 2. Sampling Strategies

Three strategies are supported via `SamplingConfig.strategy`:

1. **`connectivity_bfs` (default)**: Builds an undirected adjacency map across `(node_type, local_idx)` pairs, samples a target seed node using a local RNG, and expands a connected target patch via BFS up to `target_quota`. From the remaining disjoint nodes, expands a connected context patch via BFS up to `context_quota`. If a component is exhausted before reaching quota, it jumps to another component and records `fallback_used="multi_component_jump"`.
2. **`stratified_random`**: Samples target and context nodes proportionally across present node types while maintaining disjointness.
3. **`random_node`**: Uniformly samples disjoint target and context node sets across the global node pool.

## 3. Context/Target Separation

By default (`allow_shared_anchors=False`), context and target node sets are strictly disjoint:

`context_node_ids ∩ target_node_ids = ∅`

If `allow_shared_anchors=True` is explicitly enabled with `max_shared_anchors > 0`, up to `max_shared_anchors` context nodes may also be included in the target view and are explicitly listed in `SamplingResult.shared_anchor_ids`. Even then, target-only edges and target labels never appear in `context_data`.

## 4. Leakage Prevention

`HeteroGraphSampler` and `validate_sampling_result` enforce five leakage barriers:

1. **Node leakage**: Disjoint node sets by default.
2. **Edge leakage**: Induced-subgraph filtering keeps an edge in a view if and only if **both** source and destination endpoints belong to that view. Cross-boundary edges are excluded and counted in `cross_boundary_edge_count`.
3. **Feature leakage**: Node feature slices are `.clone()`d directly from `source_data` only for the nodes in that view.
4. **Label leakage**: Node labels (`y`) and edge labels (`y`, `risk_score`) are never read during sampling and are omitted from `context_data` and `target_data`.
5. **Temporal leakage**: Sampling operates strictly within a single input `HeteroData` snapshot (aligned with `BehaviorGraphDataset.from_temporal_windows()`).

## 5. Node and Edge Selection Rules

- Local node indices in each view are sorted deterministically by original index and remapped to `[0, num_view_nodes)`.
- Original `node_ids` are preserved in `view[ntype].node_ids` (with deterministic `"{ntype}:{idx}"` fallback if absent on synthetic graphs).
- Zero-node types retain `(0, 39)` tensors so `TypedInputProjector` and `HeteroHGTEncoder` process all 8 canonical types seamlessly.
- `edge_attr` tensors are filtered with the exact same boolean mask as `edge_index`, preserving `(num_view_edges, 45)` alignment.

## 6. Reverse-Edge Handling

When `source_data` includes `rev_<REL>` edge stores (`is_reverse_edge=True`), the sampler applies the exact same induced-subgraph endpoint check (`u in view[src_t]` and `v in view[dst_t]`) and preserves `is_reverse_edge=True`. Reverse edges cannot bridge context and target nodes.

## 7. Configuration Defaults

| Parameter | Default | Description |
|---|---|---|
| `context_ratio` | `0.55` | Fraction of source nodes targeted for context view |
| `target_ratio` | `0.35` | Fraction of source nodes targeted for target view |
| `min_context_nodes` | `1` | Minimum context nodes |
| `min_target_nodes` | `1` | Minimum target nodes |
| `max_context_nodes` | `None` | Optional upper bound on context nodes |
| `max_target_nodes` | `None` | Optional upper bound on target nodes |
| `strategy` | `"connectivity_bfs"` | Patch selection strategy |
| `seed` | `42` | Local RNG seed |
| `prefer_connected` | `True` | Prefer connected BFS expansion |
| `allow_shared_anchors` | `False` | Disabled by default |
| `max_shared_anchors` | `0` | Must be `0` when `allow_shared_anchors=False` |
| `strict_min_nodes` | `False` | Raise `InsufficientGraphError` vs graceful `partial_small_graph` |

## 8. Metadata

`SamplingResult` records: `status`, `seed`, `strategy`, `allow_shared_anchors`, `context_node_counts`, `target_node_counts`, `context_edge_counts`, `target_edge_counts`, `context_node_ids`, `target_node_ids`, `shared_anchor_ids`, `excluded_node_ids`, `cross_boundary_edge_count`, `dropped_edge_count`, `connectivity_stats`, `satisfied_constraints`, `fallback_used`, `warnings`, and `leakage_check_passed`.

## 9. Reproducibility

`HeteroGraphSampler.sample()` instantiates a local `random.Random(self.config.seed)` per call and never modifies global `random`, `numpy.random`, or `torch` RNG state.

## 10. Limitations of Current Synthetic Graphs

The current Phase 2/3 synthetic behavior graphs contain ~19 nodes total (`Process: 5`, `File: 3`, `Network: 3`, `Registry: 2`, `Memory: 1`, `Mutex: 2`, `Attribute: 2`, `System: 1`) and 120 edges. Disjointly splitting 19 nodes means some entity types in a view have 0 nodes, and `Context` or `Target` patches are small (~7–10 nodes).

## 11. Passing Sampled Graphs to Existing Encoders

`result.context_data` and `result.target_data` are standard PyG `HeteroData` objects with all canonical node types and `(N_t, 39)` node features, and can be passed directly into `ContextTargetEncoderPair.encode_context(result.context_data)` and `ContextTargetEncoderPair.encode_target(result.target_data)`.

## 12. Deferred to Phase 4.5+

- Att-LPA / Attention-Guided Adaptive Partitioning
- Latent predictor network & Smooth L1 / VICReg / InfoNCE JEPA loss
- Training loop, optimizer, and actual model training
- Threat detection / identity assurance heads, DP-SGD, ZK proofs, RO-TDM state machine

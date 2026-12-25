# Phase 4.5 — JEPA Predictor and Latent Prediction Objective

**Project:** Dual-Aspect Graph-JEPA — Privacy-preserving, resilience-oriented Zero Trust control plane for Industry 5.0 cyber-physical systems.

**Phase status:** Complete

---

## 1. Latent Aggregation Design

[`TypeAwareLatentAggregator`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/models/latent_aggregator.py) converts per-node-type HGT embedding dictionaries `{node_type: Tensor[N_t, 32]}` into a fixed-size patch representation of dimension `264`:

- **Mean pooling per canonical node type**: For each type with `N_t > 0`, computes `emb.mean(dim=0)` (dimension `32`).
- **Empty/missing node types**: Zero-padded with `torch.zeros(32)` and assigned `0.0` in the presence mask so NaNs never occur.
- **Shared parameter-free aggregator**: Both Context and Target branches use the same deterministic aggregation logic; the Target branch sets `detach=True`.

## 2. Canonical Node Type Ordering

All aggregations iterate strictly over `CANONICAL_ENTITY_TYPES`:
`("Process", "File", "Network", "Registry", "Memory", "Mutex", "Attribute", "System")` (8 types).

## 3. Presence Mask Design

An 8-element `float32` vector where `presence_mask[i] = 1.0` if `emb_dict[type_i]` exists and has `N_t > 0`, else `0.0`.
The full patch latent is concatenated as:
`[type_0_pool (32), ..., type_7_pool (32), presence_mask (8)]` → total dimension **`8 × 32 + 8 = 264`**.

## 4. Predictor Architecture

[`JEPAPredictor`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/models/jepa_predictor.py) is a lightweight MLP configured via [`JEPAPredictorConfig`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/models/jepa_predictor.py):
- `num_layers=2` hidden blocks of `Linear -> LayerNorm -> GELU -> Dropout(0.1)` (`hidden_dim=128`)
- Final `Linear(128, 264)` projection
- Accepts only Context patch latents; never accesses target graph features, embeddings, or labels.

## 5. Predictor Input/Output Dimensions

- Input: `(264,)` or `(B, 264)`
- Output: `(264,)` or `(B, 264)`

## 6. JEPA Loss Formulation

[`MaskedHeteroJEPALoss`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/models/jepa_objective.py) computes masked Smooth L1 loss (`beta=1.0`) between `predicted_latent[:256]` and `target_latent.detach()[:256]`, restricted strictly to canonical node types present in the target patch (`target_presence_mask[i] > 0.5`):

$$\mathcal{L}_{\text{JEPA}} = \frac{1}{|V_{\text{target}}|} \sum_{i \in V_{\text{target}}} \text{SmoothL1}\!\left(\hat{z}_i,\; \text{sg}(z_i)\right)$$

If `|V_target| == 0`, returns `JEPALossResult(valid=False, status="empty_target_patch", loss=None)` (or raises `EmptyTargetPatchError` if `raise_on_empty_target=True`).

## 7. Stop-Gradient Behavior

- Target Encoder runs under `torch.no_grad()` inside `ContextTargetEncoderPair.encode_target()`.
- `TypeAwareLatentAggregator(..., detach=True)` detaches target latents and masks.
- `MaskedHeteroJEPALoss` calls `.detach()` on `target_latent` and `target_presence_mask` before loss calculation.

## 8. Gradient Flow

| Component | Receives Gradients? |
|---|---|
| Context Encoder | YES |
| Latent Aggregator | Parameter-free (passes Context gradients through) |
| JEPA Predictor | YES |
| Target Encoder | NO |
| Target Latent | NO (`grad_fn is None`) |

## 9. Integration Pipeline

[`GraphJEPAModule`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/models/jepa_objective.py) connects:
`SamplingResult` → `encode_context` / `encode_target` → `TypeAwareLatentAggregator` → `JEPAPredictor` → `MaskedHeteroJEPALoss`.

## 10. Test Results

Verified in [`tests/test_phase4_5_jepa_objective.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/tests/test_phase4_5_jepa_objective.py) under `.venv_phase4`.

## 11. Limitations

- Uses mean pooling rather than learnable attention pooling.
- `HGTConv` still does not consume 45-dim `edge_attr` (inherited from Phase 4.2).
- Single-graph synthetic patches are small (~7–10 nodes), so some types are absent per patch.

## 12. Deferred to Phase 4.6+

- Training loop, optimizer, EMA step schedule, and convergence experiments
- Att-LPA / attention-guided adaptive partitioning
- Threat detection and identity assurance heads
- Differential privacy, zero-knowledge proofs, and RO-TDM state machine

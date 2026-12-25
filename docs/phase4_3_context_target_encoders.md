# Phase 4.3 — Context and Target Encoders with EMA Synchronization

**Project:** Dual-Aspect Graph-JEPA — Privacy-preserving, resilience-oriented Zero Trust control plane for Industry 5.0 cyber-physical systems.

**Phase status:** ✅ Complete

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Context Encoder](#2-context-encoder)
3. [Target Encoder](#3-target-encoder)
4. [EMA Equation and Parameter Freezing](#4-ema-equation-and-parameter-freezing)
5. [ContextTargetEncoderPair API](#5-contexttargetencoderpair-api)
6. [Tau Validation Fix (Regression)](#6-tau-validation-fix-regression)
7. [Usage Example](#7-usage-example)
8. [Test Results](#8-test-results)
9. [Limitations](#9-limitations)
10. [Deferred to Phase 4.4+](#10-deferred-to-phase-44)

---

## 1. Architecture Overview

Phase 4.3 introduces the two-encoder JEPA architecture (Assran et al., 2023 — I-JEPA; Grill et al., 2020 — BYOL) adapted for heterogeneous cybersecurity behavior graphs.

```mermaid
flowchart LR
    G["HeteroData\n(behavior graph)"]
    G -->|encode_context| CE["Context Encoder\nCyberHeteroGraphEncoder\n✓ trainable\n✓ grad flows"]
    G -->|encode_target| TE["Target Encoder\nCyberHeteroGraphEncoder\n✗ frozen\n✗ no grad_fn"]
    CE -->|EMA update_target_ema| TE
    CE --> CE_out["{ntype: Tensor[N, 32]}\nfor predictor / loss"]
    TE --> TE_out["{ntype: Tensor[N, 32]}\nstop-gradient targets"]
```

Both encoders share the same **architecture**: `TypedInputProjector → HeteroHGTEncoder`.

The difference is entirely in **how parameters are updated**:
- Context encoder: standard gradient descent (future Phase 4.4+).
- Target encoder: EMA only, never touched by an optimizer.

---

## 2. Context Encoder

| Property | Value |
|---|---|
| Class | `CyberHeteroGraphEncoder` |
| Mode | `train()` |
| `requires_grad` | `True` for all parameters |
| Updated by | Gradient descent (optimizer, Phase 4.4+) |
| Input | `HeteroData` |
| Output | `{node_type: Tensor[N_t, hidden_dim]}` |

The context encoder receives graph subgraphs (Phase 4.4+ will implement masking/sampling) and produces node embeddings that form the input to the future latent predictor.

---

## 3. Target Encoder

| Property | Value |
|---|---|
| Class | `CyberHeteroGraphEncoder` |
| Mode | `eval()` (always) |
| `requires_grad` | `False` for all parameters |
| Updated by | EMA only (see §4) |
| Output | `{node_type: Tensor[N_t, hidden_dim]}` — no `grad_fn` |

The target encoder is a momentum-updated copy of the context encoder. Its parameters move slowly toward the online (context) parameters, producing stable regression targets. The forward pass is always wrapped in `torch.no_grad()`, so no computational graph escapes.

---

## 4. EMA Equation and Parameter Freezing

### EMA Update

At each training step:

$$\theta_{\text{target}} \leftarrow \tau \cdot \theta_{\text{target}} + (1-\tau) \cdot \theta_{\text{context}}$$

where $\tau \in [0.0, 1.0)$ is the momentum coefficient (default **0.996**).

| τ value | Effect |
|---|---|
| τ → 0 | Target becomes a copy of context each step |
| τ → 1 | Target barely changes (maximum momentum) |
| τ = 0.996 | Slow update; common default in BYOL / I-JEPA |

> [!IMPORTANT]
> τ = 1.0 is **invalid** (open upper bound). A `ValueError` is raised by `HeteroEncoderConfig.validate()`, `update_ema_target_encoder`, and `ContextTargetEncoderPair.update_target_ema` when τ ≥ 1.0. This was a bug in Phase 4.2 (which allowed `<= 1.0`); it is fixed in Phase 4.3.

### EMA Coverage

EMA covers **all parameters** returned by `CyberHeteroGraphEncoder.parameters()`:

| Parameter group | Included |
|---|---|
| `projector.projections.<ntype>.0.weight` (Linear) | ✅ |
| `projector.projections.<ntype>.0.bias` | ✅ |
| `projector.projections.<ntype>.1.weight` (LayerNorm) | ✅ |
| `projector.projections.<ntype>.1.bias` | ✅ |
| `hgt.convs.<i>.*` (HGTConv weights) | ✅ |
| `hgt.norms.<i>.<ntype>.weight` (LayerNorm) | ✅ |
| `hgt.norms.<i>.<ntype>.bias` | ✅ |

> [!NOTE]
> `LayerNorm` has no running-statistics buffers (unlike `BatchNorm`), so parameter-only EMA via `zip(parameters())` is sufficient and correct.

---

## 5. ContextTargetEncoderPair API

### Construction

```python
from src.models import ContextTargetEncoderPair, HeteroEncoderConfig

config = HeteroEncoderConfig(
    input_dim=39,
    hidden_dim=32,
    num_layers=2,
    num_heads=2,
    dropout=0.1,
    ema_tau=0.996,
)
pair = ContextTargetEncoderPair(metadata=data.metadata(), config=config)
```

### Methods

| Method | Signature | Description |
|---|---|---|
| `encode_context` | `(data: HeteroData) → Dict[str, Tensor]` | Forward pass through trainable context encoder; full gradient graph. |
| `encode_target` | `(data: HeteroData) → Dict[str, Tensor]` | Forward pass through frozen target encoder; no `grad_fn` on outputs. |
| `update_target_ema` | `(tau: float \| None = None) → None` | EMA update step. Uses `config.ema_tau` if `tau=None`. |
| `reset_target_from_context` | `() → None` | Re-initializes target params to equal context params. Target remains frozen. |
| `parameter_counts` | `() → Dict[str, int]` | Returns `{context_total, target_total, context_projector, context_hgt}`. |

### Properties

| Property | Description |
|---|---|
| `config` | Shared `HeteroEncoderConfig` |
| `ema_tau` | Current EMA tau (read from config) |
| `context_encoder` | The trainable `CyberHeteroGraphEncoder` |
| `target_encoder` | The frozen `CyberHeteroGraphEncoder` |

---

## 6. Tau Validation Fix (Regression)

**Bug fixed in Phase 4.3:**

Phase 4.2 `HeteroEncoderConfig.validate()` used `<= 1.0`, meaning τ = 1.0 was silently accepted. With τ = 1.0 the EMA update becomes a no-op: target parameters never change regardless of context evolution.

**Files changed:**
- `src/models/encoder_config.py` — line 40: `<= 1.0` → `< 1.0`
- `src/models/hgt_encoder.py` — line 184: `<= 1.0` → `< 1.0`

**Tests added:** `TestHTauValidationRegression` (5 tests: H1–H5).

---

## 7. Usage Example

```python
import torch
from torch_geometric.data import HeteroData
from src.models import ContextTargetEncoderPair, HeteroEncoderConfig

# 1. Build a HeteroData object from the Phase 3 pipeline
data: HeteroData = ...  # from GraphBundleConverter

# 2. Construct the encoder pair
pair = ContextTargetEncoderPair(
    metadata=data.metadata(),
    config=HeteroEncoderConfig(ema_tau=0.996),
)

# 3. Context forward (gradients available)
ctx_embeddings = pair.encode_context(data)   # {ntype: Tensor[N_t, 32]}

# 4. Target forward (no gradients — stop-gradient targets)
tgt_embeddings = pair.encode_target(data)    # {ntype: Tensor[N_t, 32]}

# 5. EMA update (called once per training step, after optimizer.step())
pair.update_target_ema()   # uses config.ema_tau = 0.996

# 6. Parameter counts
print(pair.parameter_counts())
# {'context_total': <N>, 'target_total': <N>, ...}
```

---

## 8. Test Results

**Test file:** `tests/test_phase4_3_encoders.py`

| Category | Tests | Description |
|---|---|---|
| A. Initialization | 3 | Param name equality, numeric equality at init, state_dict key parity |
| B. Gradients | 4 | Context receives grads, target has no grad_fn, target frozen, context trainable |
| C. EMA behaviour | 5 | Exact math (3.5 check), tau=0 copy, tau≈1 small change, invalid tau raises, config tau used |
| D. EMA coverage | 3 | Projector, HGT conv, LayerNorm params all updated |
| E. Forward pass | 4 | Shapes for all 8 types, target shapes, all finite, empty edge store |
| F. Determinism | 1 | Fixed seed → identical target outputs |
| G. Device | 1 | All tensors on CPU, no CUDA required |
| H. Tau regression | 5 | Config tau=1.0 raises, standalone EMA tau=1.0 raises, pair tau=1.0 raises, tau=0.0 valid, reset restores equality |
| **Total** | **26** | |

> [!NOTE]
> Regression tests (Phase 2–4.2) are run separately and must all pass before this phase is declared complete.

---

## 9. Limitations

1. **`HGTConv` does not consume `edge_attr`**: The 45-dimensional continuous edge features remain attached to `HeteroData` but are not consumed by any HGT layer. This is a known limitation documented in `hgt_encoder.py` and inherited in Phase 4.3.

2. **No subgraph masking/sampling**: Phase 4.3 accepts full graphs. The JEPA context/target distinction currently applies to the full graph, not to masked patches. Masking is deferred to Phase 4.4.

3. **No predictor network**: The latent predictor that maps context embeddings to predicted target embeddings is not implemented. No loss is computed in this phase.

4. **CPU-only**: All tests run on CPU. GPU execution is architecturally supported (parameters on GPU would work) but is not tested in Phase 4.3 because no CUDA device is available.

5. **`ema_tau` is frozen in config**: `HeteroEncoderConfig` is `frozen=True`, so tau cannot be mutated after construction. The `update_target_ema(tau=...)` argument allows overriding per-call.

---

## 10. Deferred to Phase 4.4+

The following components are **explicitly not implemented** in Phase 4.3:

| Component | Reason |
|---|---|
| Latent predictor (MLP or attention) | Phase 4.4 |
| Graph patch / subgraph masking | Phase 4.4 |
| JEPA prediction loss (L2 / VICReg) | Phase 4.4 |
| Threat classification head | Later phase |
| Differential privacy (DP-SGD) | Later phase |
| Zero-knowledge proof integration | Later phase |
| Multi-GPU / distributed training | Not required for research prototype |
| Edge-aware message passing (edge_attr) | Requires custom HGT variant |

---

*Document last updated: Phase 4.3 completion.*
*All test results verified against actual execution in `.venv_phase4` (Python 3.11.9, PyTorch 2.15.0+cpu, PyG 2.8.1).*

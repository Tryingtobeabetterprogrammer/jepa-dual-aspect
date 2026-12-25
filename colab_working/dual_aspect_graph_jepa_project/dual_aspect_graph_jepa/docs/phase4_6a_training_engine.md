# Phase 4.6A — Training Engine Implementation

**Project:** Dual-Aspect Graph-JEPA — Privacy-preserving, resilience-oriented Zero Trust control plane for Industry 5.0 cyber-physical systems.

**Phase status:** Complete (local development & testing only; full GPU training deferred to Kaggle after dataset expansion)

---

## 1. Architecture Overview

Phase 4.6A adds `src/training/`, reusing all existing Phase 4.2–4.5 components without duplication:

- [`src/training/training_config.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/training/training_config.py): `TrainingConfig`, `resolve_device`
- [`src/training/metrics_logger.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/training/metrics_logger.py): `EpochMetrics`, `MetricsLogger`, `get_gpu_memory_mb`
- [`src/training/checkpoint_manager.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/training/checkpoint_manager.py): `CheckpointManager`
- [`src/training/trainer.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/training/trainer.py): `GraphJEPATrainer`, `set_global_reproducibility_seed`, `move_hetero_data_to_device`
- [`src/training/__init__.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/training/__init__.py): package exports

## 2. Training Step Flow

For each sampled step in an epoch:
1. Sample leakage-safe Context and Target views via `HeteroGraphSampler`.
2. Move cloned views to `self.device` (`cpu` or `cuda`).
3. Forward pass through `GraphJEPAModule(ctx_data, tgt_data)`.
4. Skip step cleanly if `loss_result.valid` is `False` (e.g., `"empty_target_patch"`).
5. Check loss finiteness; backpropagate through Context Encoder and Predictor only.
6. Apply optional gradient norm clipping (`grad_clip_norm`).
7. Execute `AdamW.step()` strictly on Context Encoder + Predictor parameters.
8. Update Target Encoder via EMA (`update_target_ema`) **strictly after** `optimizer.step()`.

## 3. Validation, Checkpointing & Device Management

- **Validation**: Runs under `torch.no_grad()` in `.eval()` mode with zero optimizer or EMA updates.
- **Checkpointing**: Saves `online_encoder_state_dict`, `target_encoder_state_dict`, `predictor_state_dict`, `optimizer_state_dict`, `epoch`, `training_config`, `seed`, and `history`. Supports full resumption via `resume_from_checkpoint()`.
- **Device Management**: Supports `"auto"`, `"cpu"`, `"cuda"`, and `"cuda:<idx>"` without hardcoded Kaggle paths; logs GPU memory usage when CUDA is active.

## 4. Limitations & Scope

- Executed and verified locally on CPU only (`test_06_cuda_training_smoke_test` skips when CUDA is unavailable locally).
- No large-scale training, dataset expansion, or governance/privacy modules were implemented in Phase 4.6A.

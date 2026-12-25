"""
Phase 4.6A Training Engine for Dual-Aspect Graph-JEPA.

Orchestrates reproducible local CPU / CUDA training steps using:
  - Phase 4.2/4.3 ContextTargetEncoderPair
  - Phase 4.4 HeteroGraphSampler (leakage-safe patch selection)
  - Phase 4.5 TypeAwareLatentAggregator, JEPAPredictor, MaskedHeteroJEPALoss
  - AdamW optimizer strictly over trainable online encoder + predictor parameters
  - EMA target update strictly AFTER optimizer.step()
  - Gradient-free validation, checkpointing/resumption, and structured metrics logging
"""

from dataclasses import replace
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.optim import AdamW
from torch_geometric.data import HeteroData

from src.models.jepa_objective import GraphJEPAModule
from src.sampling.hetero_sampler import HeteroGraphSampler
from src.sampling.sampler_config import SamplingConfig
from src.training.checkpoint_manager import CheckpointManager
from src.training.metrics_logger import EpochMetrics, MetricsLogger, get_gpu_memory_mb
from src.training.training_config import TrainingConfig, resolve_device


def set_global_reproducibility_seed(seed: int) -> None:
    """Sets Python, NumPy, and PyTorch RNG seeds (including CUDA when available)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_hetero_data_to_device(data: HeteroData, device: torch.device) -> HeteroData:
    """
    Returns a cloned `HeteroData` with tensors moved to `device` without mutating `data`.
    """
    cloned = data.clone()
    return cloned.to(device)


class GraphJEPATrainer:
    """
    Modular, reproducible training engine for `GraphJEPAModule`.
    """

    def __init__(
        self,
        jepa_module: GraphJEPAModule,
        config: Optional[TrainingConfig] = None,
        sampling_config: Optional[SamplingConfig] = None,
    ):
        self.config = config or TrainingConfig()
        self.config.validate()

        self.sampling_config = sampling_config or SamplingConfig(seed=self.config.seed)
        self.sampling_config.validate()

        self.device: torch.device = resolve_device(self.config.device)
        self.jepa_module = jepa_module.to(self.device)

        # Ensure target encoder stays frozen & eval
        self.jepa_module.encoder_pair.target_encoder.eval()
        for param in self.jepa_module.encoder_pair.target_encoder.parameters():
            param.requires_grad = False

        # Optimizer strictly over trainable online encoder + predictor parameters
        self.trainable_params = [
            p
            for p in (
                list(self.jepa_module.encoder_pair.context_encoder.parameters())
                + list(self.jepa_module.predictor.parameters())
            )
            if p.requires_grad
        ]
        if not self.trainable_params:
            raise ValueError("No trainable parameters found for AdamW optimizer.")

        self.optimizer = AdamW(
            self.trainable_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        self.checkpoint_manager = CheckpointManager(self.config.checkpoint_dir)
        self.logger = MetricsLogger(
            log_dir=self.config.log_dir,
            log_to_console=self.config.log_to_console,
        )
        self.current_epoch: int = 0
        self.history: List[EpochMetrics] = []

    def _compute_grad_norm(self) -> float:
        total_sq = 0.0
        for p in self.trainable_params:
            if p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    raise FloatingPointError("Non-finite gradient detected.")
                param_norm = float(p.grad.detach().data.norm(2).item())
                total_sq += param_norm * param_norm
        return total_sq ** 0.5

    def _train_step_on_graph(
        self,
        source_graph: HeteroData,
        step_seed: int,
    ) -> Tuple[Optional[float], Optional[float], bool]:
        """
        Executes one sampling + forward + backward + optimizer + EMA step.
        Returns `(loss_value, grad_norm, was_valid_sample)`.
        """
        sampler = HeteroGraphSampler(replace(self.sampling_config, seed=step_seed))
        sample = sampler.sample(source_graph)

        ctx_data = move_hetero_data_to_device(sample.context_data, self.device)
        tgt_data = move_hetero_data_to_device(sample.target_data, self.device)

        self.jepa_module.encoder_pair.context_encoder.train()
        self.jepa_module.predictor.train()
        self.jepa_module.encoder_pair.target_encoder.eval()

        self.optimizer.zero_grad(set_to_none=True)
        out = self.jepa_module(ctx_data, tgt_data)
        loss_res = out["loss_result"]

        if not loss_res.valid or loss_res.loss is None:
            return None, None, False

        loss = loss_res.loss
        if not torch.isfinite(loss).all():
            if self.config.fail_on_non_finite_loss:
                raise FloatingPointError("Non-finite JEPA training loss detected.")
            return None, None, False

        loss.backward()

        if self.config.grad_clip_norm is not None:
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    self.trainable_params,
                    max_norm=self.config.grad_clip_norm,
                ).item()
            )
            if not np.isfinite(grad_norm):
                if self.config.fail_on_non_finite_loss:
                    raise FloatingPointError("Non-finite gradient norm detected.")
                self.optimizer.zero_grad(set_to_none=True)
                return None, None, False
        else:
            grad_norm = self._compute_grad_norm()

        self.optimizer.step()

        # EMA update strictly AFTER optimizer.step()
        self.jepa_module.encoder_pair.update_target_ema(tau=self.config.ema_tau)

        return float(loss.detach().item()), grad_norm, True

    @torch.no_grad()
    def validate(
        self,
        val_graphs: Sequence[HeteroData],
        val_samples_per_epoch: Optional[int] = None,
        seed_offset: int = 100_000,
    ) -> Tuple[Optional[float], int, int]:
        """
        Runs gradient-free validation without optimizer or EMA updates.
        Returns `(mean_val_loss, valid_count, skipped_count)`.
        """
        if not val_graphs:
            return None, 0, 0

        self.jepa_module.encoder_pair.context_encoder.eval()
        self.jepa_module.predictor.eval()
        self.jepa_module.encoder_pair.target_encoder.eval()

        num_steps = val_samples_per_epoch or max(1, len(val_graphs))
        losses: List[float] = []
        valid_count = 0
        skipped_count = 0

        for step_idx in range(num_steps):
            graph = val_graphs[step_idx % len(val_graphs)]
            sampler = HeteroGraphSampler(
                replace(self.sampling_config, seed=self.config.seed + seed_offset + step_idx)
            )
            sample = sampler.sample(graph)
            ctx_data = move_hetero_data_to_device(sample.context_data, self.device)
            tgt_data = move_hetero_data_to_device(sample.target_data, self.device)

            out = self.jepa_module(ctx_data, tgt_data)
            loss_res = out["loss_result"]
            if not loss_res.valid or loss_res.loss is None or not torch.isfinite(loss_res.loss).all():
                skipped_count += 1
                continue
            losses.append(float(loss_res.loss.item()))
            valid_count += 1

        mean_loss = float(sum(losses) / len(losses)) if losses else None
        return mean_loss, valid_count, skipped_count

    def resume_from_checkpoint(self, checkpoint_path: Union[str, Path]) -> Dict[str, Any]:
        """Restores encoders, predictor, optimizer, epoch counter, and history from checkpoint."""
        payload = self.checkpoint_manager.load_checkpoint(
            checkpoint_path=checkpoint_path,
            jepa_module=self.jepa_module,
            optimizer=self.optimizer,
            map_location=self.device,
        )
        self.current_epoch = int(payload["epoch"])
        loaded_history = [EpochMetrics(**m) for m in payload.get("history", [])]
        self.history = loaded_history
        self.logger.history = list(loaded_history)
        return payload

    def fit(
        self,
        train_graphs: Sequence[HeteroData],
        val_graphs: Optional[Sequence[HeteroData]] = None,
        resume_from: Optional[Union[str, Path]] = None,
    ) -> List[EpochMetrics]:
        """
        Executes the configured number of training epochs and returns `EpochMetrics` history.
        """
        if not train_graphs:
            raise ValueError("train_graphs must contain at least one HeteroData graph.")

        set_global_reproducibility_seed(self.config.seed)

        if resume_from is not None:
            self.resume_from_checkpoint(resume_from)

        start_epoch = self.current_epoch + 1
        for epoch in range(start_epoch, self.config.epochs + 1):
            t0 = time.perf_counter()
            epoch_losses: List[float] = []
            epoch_grad_norms: List[float] = []
            valid_samples = 0
            skipped_samples = 0

            for step_idx in range(self.config.samples_per_epoch):
                graph = train_graphs[step_idx % len(train_graphs)]
                step_seed = self.config.seed + (epoch - 1) * 1000 + step_idx
                loss_val, g_norm, is_valid = self._train_step_on_graph(graph, step_seed)
                if is_valid and loss_val is not None:
                    epoch_losses.append(loss_val)
                    if g_norm is not None:
                        epoch_grad_norms.append(g_norm)
                    valid_samples += 1
                else:
                    skipped_samples += 1

            train_loss = (
                float(sum(epoch_losses) / len(epoch_losses)) if epoch_losses else None
            )
            mean_grad_norm = (
                float(sum(epoch_grad_norms) / len(epoch_grad_norms))
                if epoch_grad_norms
                else None
            )

            val_loss = None
            val_valid = 0
            val_skipped = 0
            if val_graphs and (
                epoch % self.config.val_frequency == 0 or epoch == self.config.epochs
            ):
                val_loss, val_valid, val_skipped = self.validate(
                    val_graphs=val_graphs,
                    seed_offset=100_000 + epoch * 100,
                )

            duration = time.perf_counter() - t0
            gpu_alloc, gpu_max = get_gpu_memory_mb(self.device)
            lr = float(self.optimizer.param_groups[0]["lr"])

            metrics = EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                train_valid_samples=valid_samples,
                train_skipped_samples=skipped_samples,
                val_valid_samples=val_valid,
                val_skipped_samples=val_skipped,
                learning_rate=lr,
                epoch_duration_sec=round(duration, 4),
                grad_norm=mean_grad_norm,
                device=str(self.device),
                gpu_memory_allocated_mb=gpu_alloc,
                gpu_memory_max_allocated_mb=gpu_max,
            )
            self.current_epoch = epoch
            self.history.append(metrics)
            self.logger.log_epoch(metrics)

            if self.config.save_every_epochs > 0 and (
                epoch % self.config.save_every_epochs == 0 or epoch == self.config.epochs
            ):
                self.checkpoint_manager.save_checkpoint(
                    epoch=epoch,
                    jepa_module=self.jepa_module,
                    optimizer=self.optimizer,
                    config=self.config,
                    history=self.history,
                )

        return list(self.history)

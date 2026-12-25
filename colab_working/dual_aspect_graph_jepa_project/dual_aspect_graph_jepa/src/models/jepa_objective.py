"""
Phase 4.5 JEPA Prediction Objective and End-to-End Integration Module.

Implements:
  - `MaskedHeteroJEPALoss`: Masked Smooth L1 loss over present canonical target node types,
    with mandatory target stop-gradient (`detach()`) and explicit invalid-loss handling
    when a target patch has zero present node types.
  - `GraphJEPAModule`: Connects `ContextTargetEncoderPair`, `TypeAwareLatentAggregator`,
    `JEPAPredictor`, and `MaskedHeteroJEPALoss` without performing training.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import HeteroData

from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES
from src.models.context_target_pair import ContextTargetEncoderPair
from src.models.jepa_predictor import JEPAPredictor, JEPAPredictorConfig
from src.models.latent_aggregator import TypeAwareLatentAggregator
from src.sampling.hetero_sampler import SamplingResult


class EmptyTargetPatchError(ValueError):
    """Raised when `raise_on_empty_target=True` and target patch has 0 present node types."""


@dataclass
class JEPALossResult:
    """Structured diagnostic output of `MaskedHeteroJEPALoss`."""

    loss: Optional[Tensor]
    per_type_loss: Dict[str, float]
    valid_target_type_count: int
    target_presence_mask: Tensor
    predicted_latent_dim: int
    target_latent_dim: int
    is_finite: bool
    valid: bool
    status: str


class MaskedHeteroJEPALoss(nn.Module):
    """
    Computes Smooth L1 loss between predicted target latent and detached target latent,
    masked strictly to canonical node types present in the target patch.

    Missing target node types (`presence_mask[i] == 0`) are excluded from both the
    numerator and denominator so they are never penalized and never cause NaNs.
    """

    def __init__(
        self,
        node_types: Sequence[str] = CANONICAL_ENTITY_TYPES,
        hidden_dim: int = 32,
        beta: float = 1.0,
        raise_on_empty_target: bool = False,
    ):
        super().__init__()
        if not node_types:
            raise ValueError("node_types must be non-empty.")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}.")
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}.")

        self.node_types: Tuple[str, ...] = tuple(node_types)
        self.num_types: int = len(self.node_types)
        self.hidden_dim: int = hidden_dim
        self.expected_latent_dim: int = self.num_types * self.hidden_dim + self.num_types
        self.beta: float = beta
        self.raise_on_empty_target: bool = raise_on_empty_target

    def forward(
        self,
        predicted_latent: Tensor,
        target_latent: Tensor,
        target_presence_mask: Optional[Tensor] = None,
    ) -> JEPALossResult:
        if not isinstance(predicted_latent, Tensor) or not isinstance(target_latent, Tensor):
            raise TypeError("predicted_latent and target_latent must be Tensors.")
        if predicted_latent.ndim != 1 or target_latent.ndim != 1:
            raise ValueError(
                f"Expected 1D latent vectors, got {predicted_latent.shape} and {target_latent.shape}."
            )
        if predicted_latent.shape[0] != self.expected_latent_dim:
            raise ValueError(
                f"predicted_latent dim mismatch: expected {self.expected_latent_dim}, "
                f"got {predicted_latent.shape[0]}."
            )
        if target_latent.shape[0] != self.expected_latent_dim:
            raise ValueError(
                f"target_latent dim mismatch: expected {self.expected_latent_dim}, "
                f"got {target_latent.shape[0]}."
            )
        if not torch.isfinite(predicted_latent).all():
            raise ValueError("Non-finite values in predicted_latent.")
        if not torch.isfinite(target_latent).all():
            raise ValueError("Non-finite values in target_latent.")

        # Mandatory stop-gradient protection on target representations
        target_det = target_latent.detach()

        type_block_dim = self.num_types * self.hidden_dim
        if target_presence_mask is None:
            mask_det = target_det[type_block_dim:].detach()
        else:
            if target_presence_mask.shape != (self.num_types,):
                raise ValueError(
                    f"target_presence_mask shape mismatch: expected ({self.num_types},), "
                    f"got {tuple(target_presence_mask.shape)}."
                )
            mask_det = target_presence_mask.detach()

        present_indices = [
            i for i in range(self.num_types) if float(mask_det[i].item()) > 0.5
        ]
        valid_count = len(present_indices)

        if valid_count == 0:
            if self.raise_on_empty_target:
                raise EmptyTargetPatchError(
                    "Target patch contains zero present canonical node types; cannot compute JEPA loss."
                )
            return JEPALossResult(
                loss=None,
                per_type_loss={},
                valid_target_type_count=0,
                target_presence_mask=mask_det,
                predicted_latent_dim=int(predicted_latent.shape[0]),
                target_latent_dim=int(target_det.shape[0]),
                is_finite=False,
                valid=False,
                status="empty_target_patch",
            )

        pred_types = predicted_latent[:type_block_dim].view(self.num_types, self.hidden_dim)
        tgt_types = target_det[:type_block_dim].view(self.num_types, self.hidden_dim)

        per_type_losses: list[Tensor] = []
        per_type_loss_dict: Dict[str, float] = {}
        for idx in present_indices:
            ntype = self.node_types[idx]
            type_loss = F.smooth_l1_loss(
                pred_types[idx],
                tgt_types[idx],
                beta=self.beta,
                reduction="mean",
            )
            per_type_losses.append(type_loss)
            per_type_loss_dict[ntype] = float(type_loss.detach().item())

        total_loss = torch.stack(per_type_losses).mean()
        is_finite = bool(torch.isfinite(total_loss).all().item())
        if not is_finite:
            raise ValueError("Computed JEPA loss is non-finite.")

        return JEPALossResult(
            loss=total_loss,
            per_type_loss=per_type_loss_dict,
            valid_target_type_count=valid_count,
            target_presence_mask=mask_det,
            predicted_latent_dim=int(predicted_latent.shape[0]),
            target_latent_dim=int(target_det.shape[0]),
            is_finite=True,
            valid=True,
            status="ok",
        )


class GraphJEPAModule(nn.Module):
    """
    Phase 4.5 integration wrapper connecting:
      Context/Target Encoder Pair -> TypeAwareLatentAggregator -> JEPAPredictor -> MaskedHeteroJEPALoss.

    Preserves strict separation between context and target branches.
    Does NOT run any optimizer or training loop.
    """

    def __init__(
        self,
        encoder_pair: ContextTargetEncoderPair,
        predictor_config: Optional[JEPAPredictorConfig] = None,
        smooth_l1_beta: float = 1.0,
        raise_on_empty_target: bool = False,
    ):
        super().__init__()
        self.encoder_pair = encoder_pair
        hidden_dim = encoder_pair.config.hidden_dim
        self.aggregator = TypeAwareLatentAggregator(
            node_types=CANONICAL_ENTITY_TYPES,
            hidden_dim=hidden_dim,
        )
        pred_cfg = predictor_config or JEPAPredictorConfig(
            latent_dim=self.aggregator.output_dim,
        )
        if pred_cfg.latent_dim != self.aggregator.output_dim:
            raise ValueError(
                f"Predictor latent_dim ({pred_cfg.latent_dim}) must match aggregator "
                f"output_dim ({self.aggregator.output_dim})."
            )
        self.predictor = JEPAPredictor(pred_cfg)
        self.criterion = MaskedHeteroJEPALoss(
            node_types=CANONICAL_ENTITY_TYPES,
            hidden_dim=hidden_dim,
            beta=smooth_l1_beta,
            raise_on_empty_target=raise_on_empty_target,
        )

    def forward(
        self,
        context_data: HeteroData,
        target_data: HeteroData,
    ) -> Dict[str, Any]:
        """
        Encodes `context_data` and `target_data` independently, aggregates latents,
        predicts target latent from context latent only, and computes masked Smooth L1 loss.
        """
        ctx_emb = self.encoder_pair.encode_context(context_data)
        tgt_emb = self.encoder_pair.encode_target(target_data)

        ctx_agg = self.aggregator(ctx_emb, detach=False)
        tgt_agg = self.aggregator(tgt_emb, detach=True)

        if tgt_agg.latent.grad_fn is not None:
            raise RuntimeError("Target latent unexpectedly carries a grad_fn.")

        pred_latent = self.predictor(ctx_agg.latent)
        loss_result = self.criterion(
            predicted_latent=pred_latent,
            target_latent=tgt_agg.latent,
            target_presence_mask=tgt_agg.presence_mask,
        )

        return {
            "loss_result": loss_result,
            "context_latent": ctx_agg.latent,
            "target_latent": tgt_agg.latent,
            "predicted_latent": pred_latent,
            "context_presence_mask": ctx_agg.presence_mask,
            "target_presence_mask": tgt_agg.presence_mask,
        }

    def forward_from_sample(self, sample: SamplingResult) -> Dict[str, Any]:
        """Convenience wrapper accepting a Phase 4.4 `SamplingResult`."""
        if not isinstance(sample, SamplingResult):
            raise TypeError(f"Expected SamplingResult, got {type(sample)}.")
        return self.forward(sample.context_data, sample.target_data)

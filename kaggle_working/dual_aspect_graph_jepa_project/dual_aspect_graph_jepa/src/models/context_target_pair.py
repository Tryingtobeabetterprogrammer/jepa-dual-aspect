"""
Phase 4.3: Context and Target Encoder Pair with EMA Synchronization.

Implements the two-encoder JEPA architecture:

  - Context Encoder: trainable, receives graph subgraphs and produces embeddings
    for the context (visible) regions. All parameters are updated by gradient descent.

  - Target Encoder: a momentum-updated copy of the context encoder.
    Parameters are NEVER updated by gradients; they are updated ONLY via
    Exponential Moving Average (EMA) of the context encoder parameters:

        target_param = tau * target_param + (1 - tau) * context_param

    where `tau` ∈ [0.0, 1.0) (default 0.996, from I-JEPA / BYOL literature).

    The target encoder is always kept in eval mode and produces no computational
    graph (all forward passes are wrapped in torch.no_grad()).

ARCHITECTURAL LIMITATION (inherited from Phase 4.2):
    HGTConv does not consume 45-dimensional `edge_attr` tensors. These remain
    attached to HeteroData for future edge-aware extensions. See hgt_encoder.py.

WHAT IS NOT IMPLEMENTED HERE (deferred to Phase 4.4+):
    - Predictor / latent context-to-target predictor network
    - Block / patch masking / subgraph sampling
    - JEPA VICReg / InfoNCE / L2 prediction loss
    - Threat classification head
    - Differential privacy mechanisms
    - Zero-knowledge proof integration
"""

import copy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import HeteroData

from src.models.encoder_config import HeteroEncoderConfig
from src.models.hgt_encoder import (
    CyberHeteroGraphEncoder,
    update_ema_target_encoder,
)

MetadataType = Tuple[List[str], List[Tuple[str, str, str]]]


class ContextTargetEncoderPair(nn.Module):
    """
    Wraps a trainable Context Encoder and a frozen, momentum-updated Target Encoder
    for the Dual-Aspect Graph-JEPA architecture.

    The Context Encoder is trained by gradient descent; the Target Encoder is updated
    only via EMA.  This design is based on I-JEPA (Assran et al., 2023) and BYOL
    (Grill et al., 2020).

    Args:
        metadata:   PyG-style ``(node_types, edge_types)`` metadata tuple.
        config:     ``HeteroEncoderConfig`` instance.  Defaults to
                    ``HeteroEncoderConfig()`` if not supplied.

    Attributes:
        context_encoder:  ``CyberHeteroGraphEncoder`` — trainable, train mode.
        target_encoder:   ``CyberHeteroGraphEncoder`` — frozen, eval mode.
        config:           Shared ``HeteroEncoderConfig``.

    Example::

        pair = ContextTargetEncoderPair(metadata=data.metadata())
        ctx_emb  = pair.encode_context(data)   # {ntype: Tensor[N, 32]}
        tgt_emb  = pair.encode_target(data)    # {ntype: Tensor[N, 32]}, no grad
        pair.update_target_ema()               # EMA step
    """

    def __init__(
        self,
        metadata: MetadataType,
        config: Optional[HeteroEncoderConfig] = None,
    ):
        super().__init__()
        self.config = config or HeteroEncoderConfig()
        self.config.validate()
        self.metadata = (tuple(metadata[0]), tuple(tuple(edge) for edge in metadata[1]))

        # --- Context Encoder (trainable) ---
        self.context_encoder = CyberHeteroGraphEncoder(
            metadata=metadata,
            config=self.config,
        )
        self.context_encoder.train()

        # --- Target Encoder (frozen, EMA-updated copy) ---
        self.target_encoder: CyberHeteroGraphEncoder = copy.deepcopy(
            self.context_encoder
        )
        self.target_encoder.eval()
        for param in self.target_encoder.parameters():
            param.requires_grad = False

        # Verify initialization: target params must equal context params exactly
        self._assert_target_initialized()

    # ------------------------------------------------------------------
    # Initialization helper
    # ------------------------------------------------------------------

    def _assert_target_initialized(self) -> None:
        """
        Internal check: confirms that every target parameter equals the
        corresponding context parameter at construction time.
        Raises RuntimeError if any mismatch is found (indicates a deepcopy bug).
        """
        for (name_ctx, p_ctx), (name_tgt, p_tgt) in zip(
            self.context_encoder.named_parameters(),
            self.target_encoder.named_parameters(),
        ):
            if name_ctx != name_tgt:
                raise RuntimeError(
                    f"Parameter name mismatch after initialization: "
                    f"context='{name_ctx}', target='{name_tgt}'."
                )
            if not torch.equal(p_ctx.data, p_tgt.data):
                raise RuntimeError(
                    f"Parameter '{name_ctx}' mismatch between context and target "
                    f"after deepcopy initialization."
                )

    # ------------------------------------------------------------------
    # Forward encode methods
    # ------------------------------------------------------------------

    def encode_context(self, data: HeteroData) -> Dict[str, Tensor]:
        """
        Runs the **trainable** context encoder on ``data``.

        Returns:
            ``{node_type: Tensor[num_nodes, hidden_dim]}`` — node embeddings
            with a full computational graph (gradients flow through all
            context encoder parameters).
        """
        return self.context_encoder(data)

    def encode_target(self, data: HeteroData) -> Dict[str, Tensor]:
        """
        Runs the **frozen** target encoder on ``data``.

        The forward pass is wrapped in ``torch.no_grad()``; output tensors
        are detached and carry no ``grad_fn``.

        Returns:
            ``{node_type: Tensor[num_nodes, hidden_dim]}`` — node embeddings
            with no gradient information.
        """
        with torch.no_grad():
            embeddings = self.target_encoder(data)
        # Explicitly verify no computational graph escapes (defence-in-depth)
        for ntype, emb in embeddings.items():
            if emb.grad_fn is not None:
                raise RuntimeError(
                    f"Target encoder output for '{ntype}' unexpectedly has a "
                    f"grad_fn. This is a bug in ContextTargetEncoderPair."
                )
        return embeddings

    # ------------------------------------------------------------------
    # EMA update
    # ------------------------------------------------------------------

    def update_target_ema(self, tau: Optional[float] = None) -> None:
        """
        Updates the target encoder via EMA:

            target = tau * target + (1 - tau) * context

        Args:
            tau:  EMA momentum coefficient in [0.0, 1.0).
                  If ``None``, uses ``self.config.ema_tau`` (default 0.996).

        Raises:
            ValueError: if ``tau`` is not in [0.0, 1.0).
        """
        effective_tau = self.config.ema_tau if tau is None else tau
        if not (0.0 <= effective_tau < 1.0):
            raise ValueError(
                f"EMA tau must be in [0.0, 1.0), got {effective_tau}."
            )
        update_ema_target_encoder(
            online_encoder=self.context_encoder,
            target_encoder=self.target_encoder,
            tau=effective_tau,
        )

    # ------------------------------------------------------------------
    # Reset target from context
    # ------------------------------------------------------------------

    def reset_target_from_context(self) -> None:
        """
        Re-initializes the target encoder to be an exact copy of the
        current context encoder state.  Useful after large architectural
        changes or whenever the target needs to be re-synced from scratch.

        Target parameters remain frozen after reset.
        """
        with torch.no_grad():
            for p_ctx, p_tgt in zip(
                self.context_encoder.parameters(),
                self.target_encoder.parameters(),
            ):
                p_tgt.data.copy_(p_ctx.data)
        # Confirm that target is still in eval mode and frozen
        self.target_encoder.eval()
        for param in self.target_encoder.parameters():
            param.requires_grad = False

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def ema_tau(self) -> float:
        """Current EMA momentum coefficient (read from config)."""
        return self.config.ema_tau

    def parameter_counts(self) -> Dict[str, int]:
        """
        Returns a dict with parameter counts for quick sanity checking.

        Keys: ``'context_total'``, ``'target_total'``, ``'context_projector'``,
              ``'context_hgt'``.
        """
        def count(module: nn.Module) -> int:
            return sum(p.numel() for p in module.parameters())

        return {
            "context_total": count(self.context_encoder),
            "target_total": count(self.target_encoder),
            "context_projector": count(self.context_encoder.projector),
            "context_hgt": count(self.context_encoder.hgt),
        }

    def __repr__(self) -> str:
        counts = self.parameter_counts()
        return (
            f"ContextTargetEncoderPair(\n"
            f"  config={self.config},\n"
            f"  context_params={counts['context_total']:,},\n"
            f"  target_params={counts['target_total']:,} [frozen, EMA tau={self.config.ema_tau}]\n"
            f")"
        )

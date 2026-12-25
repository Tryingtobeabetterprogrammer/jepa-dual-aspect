"""
Phase 4.5 JEPA Predictor Network.

Maps a Context patch latent representation (default dim=264) to a predicted
Target patch latent representation (default dim=264) using a modest MLP.
The Predictor never accesses target graph features, embeddings, or labels.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


@dataclass(frozen=True)
class JEPAPredictorConfig:
    """Configuration for the Phase 4.5 `JEPAPredictor` MLP."""

    latent_dim: int = 264
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.1
    use_layer_norm: bool = True

    def validate(self) -> None:
        if self.latent_dim <= 0:
            raise ValueError(f"latent_dim must be > 0, got {self.latent_dim}.")
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {self.hidden_dim}.")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {self.num_layers}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")


class JEPAPredictor(nn.Module):
    """
    Lightweight MLP Predictor for latent Context-to-Target prediction in Graph-JEPA.
    Supports both 1D `(latent_dim,)` and 2D `(batch, latent_dim)` inputs.
    """

    def __init__(self, config: Optional[JEPAPredictorConfig] = None):
        super().__init__()
        self.config = config or JEPAPredictorConfig()
        self.config.validate()

        layers = []
        in_dim = self.config.latent_dim
        for _ in range(self.config.num_layers):
            layers.append(nn.Linear(in_dim, self.config.hidden_dim))
            if self.config.use_layer_norm:
                layers.append(nn.LayerNorm(self.config.hidden_dim))
            layers.append(nn.GELU())
            if self.config.dropout > 0.0:
                layers.append(nn.Dropout(self.config.dropout))
            in_dim = self.config.hidden_dim

        layers.append(nn.Linear(in_dim, self.config.latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, context_latent: Tensor) -> Tensor:
        if not isinstance(context_latent, Tensor):
            raise TypeError(f"Expected Tensor, got {type(context_latent)}.")
        if context_latent.ndim not in (1, 2):
            raise ValueError(
                f"Expected 1D or 2D tensor, got {context_latent.ndim}D with shape "
                f"{tuple(context_latent.shape)}."
            )
        if context_latent.shape[-1] != self.config.latent_dim:
            raise ValueError(
                f"Expected last dimension {self.config.latent_dim}, "
                f"got {context_latent.shape[-1]}."
            )
        if not torch.isfinite(context_latent).all():
            raise ValueError("Non-finite values in predictor input context_latent.")

        squeeze_back = context_latent.ndim == 1
        x = context_latent.unsqueeze(0) if squeeze_back else context_latent
        out = self.net(x)
        if squeeze_back:
            out = out.squeeze(0)

        if not torch.isfinite(out).all():
            raise ValueError("Non-finite values produced by JEPAPredictor.")

        return out

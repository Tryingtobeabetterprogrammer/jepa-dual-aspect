"""Small downstream heads for the dual-aspect Graph-JEPA prototype.

These heads are deliberately separate from JEPA pretraining. They accept latent
vectors only; graph labels and identity labels must be supplied to downstream
training/evaluation code and are never consumed by the self-supervised encoder.
"""

import torch
from torch import Tensor, nn


class BehavioralThreatHead(nn.Module):
    """Binary malicious-subgraph score from a fixed-width JEPA latent."""

    def __init__(self, latent_dim: int = 264, hidden_dim: int = 64):
        super().__init__()
        if latent_dim <= 0 or hidden_dim <= 0:
            raise ValueError("latent_dim and hidden_dim must be positive")
        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1)
        )

    def forward(self, latent: Tensor) -> Tensor:
        if latent.shape[-1] != self.network[0].in_features:
            raise ValueError("latent width does not match the configured threat head")
        return self.network(latent).squeeze(-1)

    def score(self, latent: Tensor) -> Tensor:
        """Return threat probabilities in [0, 1]."""
        return torch.sigmoid(self(latent))


class BehavioralIdentityHead(nn.Module):
    """Class H/M/HM identity-class logits from a fixed-width JEPA latent."""

    IDENTITY_CLASSES = ("H", "M", "HM")

    def __init__(self, latent_dim: int = 264, hidden_dim: int = 64):
        super().__init__()
        if latent_dim <= 0 or hidden_dim <= 0:
            raise ValueError("latent_dim and hidden_dim must be positive")
        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, len(self.IDENTITY_CLASSES)),
        )

    def forward(self, latent: Tensor) -> Tensor:
        if latent.shape[-1] != self.network[0].in_features:
            raise ValueError("latent width does not match the configured identity head")
        return self.network(latent)

    def score(self, latent: Tensor) -> Tensor:
        """Return H/M/HM class probabilities (last axis follows IDENTITY_CLASSES)."""
        return torch.softmax(self(latent), dim=-1)


class BehavioralIdentityAssuranceEngine(nn.Module):
    """Combine identity-class confidence with threat risk into an IAS score.

    IAS = P(claimed identity class | behavior latent) * (1 - threat probability).
    This is a prototype scoring rule and must be calibrated before policy use.
    """

    def __init__(self, identity_head: BehavioralIdentityHead,
                 threat_head: BehavioralThreatHead):
        super().__init__()
        self.identity_head = identity_head
        self.threat_head = threat_head

    def forward(self, latent: Tensor, claimed_class: Tensor) -> Tensor:
        if claimed_class.shape != latent.shape[:-1]:
            raise ValueError("claimed_class shape must match the latent batch dimensions")
        if torch.any(claimed_class < 0) or torch.any(
            claimed_class >= len(BehavioralIdentityHead.IDENTITY_CLASSES)
        ):
            raise ValueError("claimed_class must use class indices H=0, M=1, HM=2")
        class_probabilities = self.identity_head.score(latent)
        claimed_confidence = class_probabilities.gather(
            -1, claimed_class.long().unsqueeze(-1)
        ).squeeze(-1)
        return claimed_confidence * (1.0 - self.threat_head.score(latent))

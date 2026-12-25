"""
Configuration dataclass for the Phase 4.2 Heterogeneous Graph Encoder.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class HeteroEncoderConfig:
    """
    Configuration for `TypedInputProjector` and `HeteroHGTEncoder`.
    Default values target CPU-friendly execution on local hardware while
    remaining scalable to Kaggle GPU runs.
    """

    input_dim: int = 39
    hidden_dim: int = 32
    num_layers: int = 2
    num_heads: int = 2
    dropout: float = 0.1
    use_residual: bool = True
    use_layer_norm: bool = True
    ema_tau: float = 0.996

    def validate(self) -> None:
        if self.input_dim <= 0:
            raise ValueError(f"input_dim must be > 0, got {self.input_dim}.")
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {self.hidden_dim}.")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {self.num_layers}.")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {self.num_heads}.")
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})."
            )
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")
        if not (0.0 <= self.ema_tau < 1.0):
            raise ValueError(f"ema_tau must be in [0.0, 1.0), got {self.ema_tau}.")

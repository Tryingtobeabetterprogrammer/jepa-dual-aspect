"""
Phase 4.6A Checkpoint Manager for Saving and Resuming Dual-Aspect Graph-JEPA Training.
"""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from torch.optim import Optimizer

from src.models.jepa_objective import GraphJEPAModule
from src.training.metrics_logger import EpochMetrics
from src.training.training_config import TrainingConfig


class CheckpointManager:
    """Saves and restores full training state including encoders, predictor, optimizer, and history."""

    def __init__(self, checkpoint_dir: Union[str, Path]):
        self.checkpoint_dir = Path(checkpoint_dir)

    def save_checkpoint(
        self,
        epoch: int,
        jepa_module: GraphJEPAModule,
        optimizer: Optimizer,
        config: TrainingConfig,
        history: List[EpochMetrics],
        filename: Optional[str] = None,
    ) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        fname = filename or f"checkpoint_epoch_{epoch:04d}.pt"
        ckpt_path = self.checkpoint_dir / fname

        payload = {
            "epoch": int(epoch),
            "online_encoder_state_dict": jepa_module.encoder_pair.context_encoder.state_dict(),
            "target_encoder_state_dict": jepa_module.encoder_pair.target_encoder.state_dict(),
            "predictor_state_dict": jepa_module.predictor.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "training_config": asdict(config),
            "seed": int(config.seed),
            "history": [asdict(m) for m in history],
            # New checkpoints carry an explicit architecture/schema fingerprint.
            # Legacy checkpoints remain loadable by the low-level API, but Kaggle
            # tooling can reject them safely when this metadata is absent.
            "model_metadata": {
                "schema_version": "expanded_v12",
                "node_types": list(jepa_module.encoder_pair.metadata[0]),
                "edge_types": [list(edge) for edge in jepa_module.encoder_pair.metadata[1]],
                "encoder_config": asdict(jepa_module.encoder_pair.config),
                "predictor_config": asdict(jepa_module.predictor.config),
            },
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    @staticmethod
    def load_checkpoint(
        checkpoint_path: Union[str, Path],
        jepa_module: GraphJEPAModule,
        optimizer: Optional[Optimizer] = None,
        map_location: Union[str, torch.device] = "cpu",
    ) -> Dict[str, Any]:
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)

        jepa_module.encoder_pair.context_encoder.load_state_dict(
            payload["online_encoder_state_dict"]
        )
        jepa_module.encoder_pair.target_encoder.load_state_dict(
            payload["target_encoder_state_dict"]
        )
        jepa_module.predictor.load_state_dict(payload["predictor_state_dict"])

        # Re-enforce frozen eval state on target encoder after loading
        jepa_module.encoder_pair.target_encoder.eval()
        for param in jepa_module.encoder_pair.target_encoder.parameters():
            param.requires_grad = False

        if optimizer is not None and "optimizer_state_dict" in payload:
            optimizer.load_state_dict(payload["optimizer_state_dict"])

        return payload

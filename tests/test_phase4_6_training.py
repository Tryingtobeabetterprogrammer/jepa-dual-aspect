"""
Phase 4.6A Test Suite — Training Engine, Checkpointing, Validation, and Reproducibility.

Verifies:
  1. Actual parameter updates on Context Encoder & Predictor
  2. Context Encoder & Predictor receive gradients; Target Encoder receives NO direct gradients
  3. EMA update runs strictly AFTER optimizer step
  4. Validation causes zero parameter updates (context, target, predictor)
  5. Checkpoint save and reload
  6. Resume training from checkpoint
  7. Invalid/empty target samples handled gracefully (skipped without crash)
  8. CPU training smoke test & reproducibility with fixed seed
  9. CUDA training test (skipped when CUDA is unavailable)
  10. Numerical stability / non-finite loss handling & device/config validation

Environment: .venv_phase4 (Python 3.11.9, PyTorch 2.15.0+cpu, PyG 2.8.1)
"""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from torch_geometric.data import HeteroData

from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES
from src.graph_representation.hetero_converter import HeterogeneousGraphConverter
from src.models import (
    ContextTargetEncoderPair,
    GraphJEPAModule,
    HeteroEncoderConfig,
    JEPALossResult,
    JEPAPredictorConfig,
)
from src.sampling import SamplingConfig
from src.training import (
    CheckpointManager,
    GraphJEPATrainer,
    TrainingConfig,
    resolve_device,
)

INPUT_DIM = 39
HIDDEN_DIM = 32


def _load_real_heterodata(include_reverse_edges: bool = True) -> HeteroData:
    df = pd.read_csv(
        "data/raw/cyber_behavior_events_interleaved_seed2026_n90_s30.csv"
    )
    builder = HeterogeneousBehaviorGraphBuilder()
    graph = builder.ingest_events_dataframe(df)
    bundle = HeterogeneousGraphConverter().convert(graph)
    return bundle.to_pyg_heterodata(include_reverse_edges=include_reverse_edges)


def _build_jepa_module(metadata, seed: int = 42) -> GraphJEPAModule:
    torch.manual_seed(seed)
    pair = ContextTargetEncoderPair(
        metadata=metadata,
        config=HeteroEncoderConfig(
            input_dim=INPUT_DIM,
            hidden_dim=HIDDEN_DIM,
            num_layers=2,
            num_heads=2,
            dropout=0.0,
            ema_tau=0.9,
        ),
    )
    return GraphJEPAModule(
        encoder_pair=pair,
        predictor_config=JEPAPredictorConfig(
            latent_dim=8 * HIDDEN_DIM + 8,
            hidden_dim=64,
            num_layers=2,
            dropout=0.0,
        ),
    )


class TestPhase46ATrainingEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real_data = _load_real_heterodata(include_reverse_edges=True)

    def test_01_parameter_updates_gradients_and_post_step_ema(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            jepa = _build_jepa_module(self.real_data.metadata(), seed=42)
            cfg = TrainingConfig(
                epochs=1,
                learning_rate=1e-2,
                samples_per_epoch=1,
                ema_tau=0.9,
                device="cpu",
                seed=42,
                checkpoint_dir=tmpdir,
                save_every_epochs=0,
            )
            trainer = GraphJEPATrainer(jepa, cfg)

            # Verify target encoder parameters are NOT in optimizer
            opt_param_ids = {
                id(p) for g in trainer.optimizer.param_groups for p in g["params"]
            }
            for p in jepa.encoder_pair.target_encoder.parameters():
                self.assertNotIn(id(p), opt_param_ids)
                self.assertFalse(p.requires_grad)

            ctx_before = [
                p.detach().clone()
                for p in jepa.encoder_pair.context_encoder.parameters()
            ]
            tgt_before = [
                p.detach().clone()
                for p in jepa.encoder_pair.target_encoder.parameters()
            ]
            pred_before = [
                p.detach().clone() for p in jepa.predictor.parameters()
            ]

            loss_val, grad_norm, is_valid = trainer._train_step_on_graph(
                self.real_data, step_seed=42
            )
            self.assertTrue(is_valid)
            self.assertIsNotNone(loss_val)
            self.assertIsNotNone(grad_norm)

            # Gradients present on context & predictor, absent on target
            self.assertTrue(
                any(
                    p.grad is not None
                    for p in jepa.encoder_pair.context_encoder.parameters()
                )
            )
            self.assertTrue(
                any(p.grad is not None for p in jepa.predictor.parameters())
            )
            self.assertTrue(
                all(
                    p.grad is None
                    for p in jepa.encoder_pair.target_encoder.parameters()
                )
            )

            # Context & predictor weights actually updated
            ctx_changed = any(
                not torch.equal(b, a.detach())
                for b, a in zip(
                    ctx_before, jepa.encoder_pair.context_encoder.parameters()
                )
            )
            pred_changed = any(
                not torch.equal(b, a.detach())
                for b, a in zip(pred_before, jepa.predictor.parameters())
            )
            self.assertTrue(ctx_changed)
            self.assertTrue(pred_changed)

            # EMA equation verified against post-optimizer context params
            for tb, ca, ta in zip(
                tgt_before,
                jepa.encoder_pair.context_encoder.parameters(),
                jepa.encoder_pair.target_encoder.parameters(),
            ):
                expected = 0.9 * tb + 0.1 * ca.detach()
                self.assertTrue(torch.allclose(ta.detach(), expected, atol=1e-6))

    def test_02_validation_causes_no_parameter_updates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            jepa = _build_jepa_module(self.real_data.metadata(), seed=7)
            cfg = TrainingConfig(
                epochs=1,
                device="cpu",
                checkpoint_dir=tmpdir,
                save_every_epochs=0,
            )
            trainer = GraphJEPATrainer(jepa, cfg)

            snap = [p.detach().clone() for p in jepa.parameters()]
            val_loss, val_valid, val_skipped = trainer.validate([self.real_data])
            self.assertIsNotNone(val_loss)
            self.assertEqual(val_valid, 1)
            self.assertEqual(val_skipped, 0)

            for b, a in zip(snap, jepa.parameters()):
                self.assertTrue(torch.equal(b, a.detach()))

    def test_03_checkpoint_save_reload_and_resume(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir) / "ckpts"
            log_dir = Path(tmpdir) / "logs"

            # Train 2 epochs
            jepa1 = _build_jepa_module(self.real_data.metadata(), seed=42)
            cfg1 = TrainingConfig(
                epochs=2,
                samples_per_epoch=2,
                ema_tau=0.9,
                device="cpu",
                seed=42,
                checkpoint_dir=str(ckpt_dir),
                log_dir=str(log_dir),
                save_every_epochs=1,
            )
            trainer1 = GraphJEPATrainer(jepa1, cfg1)
            hist1 = trainer1.fit([self.real_data], val_graphs=[self.real_data])
            self.assertEqual(len(hist1), 2)
            ckpt_e2 = ckpt_dir / "checkpoint_epoch_0002.pt"
            self.assertTrue(ckpt_e2.exists())
            self.assertTrue((log_dir / "training_metrics.jsonl").exists())

            # Verify reload into a fresh module preserves exact weights & frozen target
            jepa_reload = _build_jepa_module(self.real_data.metadata(), seed=999)
            payload = CheckpointManager.load_checkpoint(ckpt_e2, jepa_reload)
            self.assertEqual(payload["epoch"], 2)
            for p1, p2 in zip(jepa1.parameters(), jepa_reload.parameters()):
                self.assertTrue(torch.equal(p1.detach(), p2.detach()))
            self.assertFalse(jepa_reload.encoder_pair.target_encoder.training)
            self.assertTrue(
                all(
                    not p.requires_grad
                    for p in jepa_reload.encoder_pair.target_encoder.parameters()
                )
            )

            # Resume from epoch 2 up to epoch 4
            jepa2 = _build_jepa_module(self.real_data.metadata(), seed=999)
            cfg2 = TrainingConfig(
                epochs=4,
                samples_per_epoch=2,
                ema_tau=0.9,
                device="cpu",
                seed=42,
                checkpoint_dir=str(ckpt_dir),
                save_every_epochs=1,
            )
            trainer2 = GraphJEPATrainer(jepa2, cfg2)
            hist2 = trainer2.fit(
                [self.real_data],
                val_graphs=[self.real_data],
                resume_from=ckpt_e2,
            )
            self.assertEqual([m.epoch for m in hist2], [1, 2, 3, 4])
            self.assertTrue((ckpt_dir / "checkpoint_epoch_0004.pt").exists())

    def test_04_invalid_samples_skipped_gracefully(self):
        # Single-node graph triggers empty_target_patch in sampler/loss
        single = HeteroData()
        for nt in CANONICAL_ENTITY_TYPES:
            single[nt].x = (
                torch.randn(1, INPUT_DIM)
                if nt == "Process"
                else torch.empty((0, INPUT_DIM))
            )
        metadata = (list(CANONICAL_ENTITY_TYPES), [("Process", "SPAWNS", "Process")])
        single[("Process", "SPAWNS", "Process")].edge_index = torch.empty(
            (2, 0), dtype=torch.long
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            jepa = _build_jepa_module(metadata, seed=10)
            cfg = TrainingConfig(
                epochs=1,
                samples_per_epoch=2,
                device="cpu",
                checkpoint_dir=tmpdir,
                save_every_epochs=0,
            )
            trainer = GraphJEPATrainer(jepa, cfg)
            hist = trainer.fit([single], val_graphs=[single])
            self.assertEqual(len(hist), 1)
            self.assertIsNone(hist[0].train_loss)
            self.assertEqual(hist[0].train_valid_samples, 0)
            self.assertEqual(hist[0].train_skipped_samples, 2)
            self.assertEqual(hist[0].val_skipped_samples, 1)

    def test_05_cpu_smoke_test_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            jepa_a = _build_jepa_module(self.real_data.metadata(), seed=123)
            jepa_b = _build_jepa_module(self.real_data.metadata(), seed=123)

            cfg_a = TrainingConfig(
                epochs=2,
                samples_per_epoch=3,
                device="cpu",
                seed=77,
                checkpoint_dir=tmpdir,
                save_every_epochs=0,
            )
            cfg_b = TrainingConfig(
                epochs=2,
                samples_per_epoch=3,
                device="cpu",
                seed=77,
                checkpoint_dir=tmpdir,
                save_every_epochs=0,
            )

            hist_a = GraphJEPATrainer(jepa_a, cfg_a).fit([self.real_data])
            hist_b = GraphJEPATrainer(jepa_b, cfg_b).fit([self.real_data])

            self.assertEqual(len(hist_a), 2)
            for ma, mb in zip(hist_a, hist_b):
                self.assertAlmostEqual(ma.train_loss, mb.train_loss, places=6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU unavailable locally")
    def test_06_cuda_training_smoke_test(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            jepa = _build_jepa_module(self.real_data.metadata(), seed=42)
            cfg = TrainingConfig(
                epochs=1,
                samples_per_epoch=2,
                device="cuda",
                seed=42,
                checkpoint_dir=tmpdir,
                save_every_epochs=0,
            )
            trainer = GraphJEPATrainer(jepa, cfg)
            hist = trainer.fit([self.real_data])
            self.assertEqual(hist[0].device, "cuda")
            self.assertIsNotNone(hist[0].gpu_memory_allocated_mb)

    def test_07_non_finite_loss_handling_and_device_validation(self):
        # Device validation
        with self.assertRaises(ValueError):
            resolve_device("invalid_tpu_device")
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")

        # Non-finite loss detection
        with tempfile.TemporaryDirectory() as tmpdir:
            jepa = _build_jepa_module(self.real_data.metadata(), seed=42)
            cfg = TrainingConfig(
                epochs=1,
                samples_per_epoch=1,
                device="cpu",
                checkpoint_dir=tmpdir,
                save_every_epochs=0,
                fail_on_non_finite_loss=True,
            )
            trainer = GraphJEPATrainer(jepa, cfg)
            nan_result = JEPALossResult(
                loss=torch.tensor(float("nan")),
                per_type_loss={},
                valid_target_type_count=1,
                target_presence_mask=torch.ones(8),
                predicted_latent_dim=264,
                target_latent_dim=264,
                is_finite=False,
                valid=True,
                status="ok",
            )
            with patch.object(
                jepa, "forward", return_value={"loss_result": nan_result}
            ):
                with self.assertRaises(FloatingPointError):
                    trainer._train_step_on_graph(self.real_data, step_seed=42)


if __name__ == "__main__":
    unittest.main(verbosity=2)

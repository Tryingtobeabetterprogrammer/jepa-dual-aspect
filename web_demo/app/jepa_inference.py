"""Lazy, inference-only loader for the existing trained Graph-JEPA artifacts."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import math
import random
import sys
import threading
from pathlib import Path
from typing import Any

from .jepa_adapter import EventMappingError, map_events_to_behavior_rows


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_REL = Path("outputs/jepa_medium_node/checkpoints/checkpoint_epoch_0010.pt")
HEADS_REL = Path("outputs/jepa_medium_node/governance_heads.pt")
MEDIUM_DIR = Path("data/expanded_v12/medium")
NODE_TYPES = ("Process", "File", "Network", "Registry", "Memory", "Mutex", "Attribute", "System")


class ActualJEPAInferenceService:
    """Restores the epoch-10 checkpoint and trained heads; never falls back to random weights."""

    def __init__(self, project_root: Path = PROJECT_ROOT):
        self.project_root = Path(project_root)
        self._lock = threading.RLock()
        self._loaded: dict[str, Any] | None = None
        self._load_error: str | None = None

    def runtime_status(self) -> dict[str, Any]:
        """Report availability without importing PyTorch or triggering blocked DLL loads."""
        required = ("torch", "torch_geometric", "pandas", "networkx", "numpy")
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        return {
            "configured": True,
            "checkpoint": str(CHECKPOINT_REL),
            "governance_heads": str(HEADS_REL),
            "dependencies_present": not missing,
            "missing_dependencies": missing,
            "inference_loaded": self._loaded is not None,
            "load_error": self._load_error,
            "execution": "lazy; actual inference only after a valid account graph is available",
        }

    @staticmethod
    def derive_training_relation_metadata(project_root: Path) -> list[tuple[str, str, str]]:
        """Reproduce the sorted HGT relation union used by train_jepa.load_graphs."""
        base: set[tuple[str, str, str]] = set()
        total_files = 0
        required = {"source_type", "target_type", "relation"}
        for split in ("train", "val", "test"):
            paths = sorted((project_root / MEDIUM_DIR / split).glob("*.csv"))
            if not paths:
                raise FileNotFoundError(f"No medium {split} CSV files under {project_root / MEDIUM_DIR / split}")
            for path in paths:
                total_files += 1
                with path.open("r", encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    if not reader.fieldnames or not required.issubset(reader.fieldnames):
                        raise ValueError(f"Missing relation metadata columns in {path.name}")
                    for row in reader:
                        src = row["source_type"]
                        dst = row["target_type"]
                        relation = row["relation"]
                        if src not in NODE_TYPES or dst not in NODE_TYPES or not relation:
                            raise ValueError(f"Invalid graph relation row in {path.name}")
                        base.add((src, relation, dst))
        if total_files == 0 or not base:
            raise ValueError("Medium training relation metadata is empty")
        # The project's ReverseEdgeBundle rule is (dst, 'rev_'+relation, src).
        all_types = base | {(dst, f"rev_{relation}", src) for src, relation, dst in base}
        return sorted(all_types)

    def _load(self) -> dict[str, Any]:
        with self._lock:
            if self._loaded is not None:
                return self._loaded
            if self._load_error is not None:
                raise RuntimeError(self._load_error)
            try:
                self._loaded = self._load_actual()
                return self._loaded
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise RuntimeError(self._load_error) from exc

    def _load_actual(self) -> dict[str, Any]:
        absent = [name for name in ("torch", "torch_geometric", "pandas", "networkx", "numpy")
                  if importlib.util.find_spec(name) is None]
        if absent:
            raise ModuleNotFoundError("Missing model runtime packages: " + ", ".join(absent))
        if str(self.project_root) not in sys.path:
            sys.path.insert(0, str(self.project_root))
        import torch
        from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES
        from src.models import (
            BehavioralIdentityAssuranceEngine,
            BehavioralIdentityHead,
            BehavioralThreatHead,
            ContextTargetEncoderPair,
            GraphJEPAModule,
            HeteroEncoderConfig,
            JEPAPredictorConfig,
        )
        from src.training.checkpoint_manager import CheckpointManager

        checkpoint = self.project_root / CHECKPOINT_REL
        heads_path = self.project_root / HEADS_REL
        if not checkpoint.is_file() or not heads_path.is_file():
            raise FileNotFoundError("Required existing epoch-10 checkpoint or governance-head file is missing")

        edge_types = self.derive_training_relation_metadata(self.project_root)
        # Match the original run_actual_jepa_inference.py construction exactly.
        random.seed(42)
        torch.manual_seed(42)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True, warn_only=True)
        encoder_config = HeteroEncoderConfig(
            input_dim=39, hidden_dim=32, num_layers=2, num_heads=2, dropout=0.1,
        )
        pair = ContextTargetEncoderPair(
            metadata=(list(CANONICAL_ENTITY_TYPES), edge_types), config=encoder_config,
        )
        model = GraphJEPAModule(
            pair,
            predictor_config=JEPAPredictorConfig(
                latent_dim=264, hidden_dim=128, num_layers=2, dropout=0.1,
            ),
        )
        # CheckpointManager uses strict load_state_dict defaults (strict=True).
        payload = CheckpointManager.load_checkpoint(checkpoint, model, map_location="cpu")
        epoch = int(payload["epoch"])
        if epoch != 10:
            raise ValueError(f"Expected epoch 10 checkpoint, restored epoch {epoch}")

        saved_heads = torch.load(heads_path, map_location="cpu", weights_only=False)
        threat_head = BehavioralThreatHead(latent_dim=32, hidden_dim=64)
        identity_head = BehavioralIdentityHead(latent_dim=32, hidden_dim=64)
        threat_head.load_state_dict(saved_heads["threat_head"], strict=True)
        identity_head.load_state_dict(saved_heads["identity_head"], strict=True)
        assurance_engine = BehavioralIdentityAssuranceEngine(identity_head, threat_head)
        model.eval()
        threat_head.eval()
        identity_head.eval()
        assurance_engine.eval()
        return {
            "torch": torch,
            "model": model,
            "pair": pair,
            "threat_head": threat_head,
            "identity_head": identity_head,
            "assurance_engine": assurance_engine,
            "edge_types": edge_types,
            "checkpoint": checkpoint,
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "heads": heads_path,
            "heads_sha256": hashlib.sha256(heads_path.read_bytes()).hexdigest(),
            "checkpoint_epoch": epoch,
            "checkpoint_metadata_present": payload.get("model_metadata") is not None,
        }

    def score_account(self, account_user_id: str, events: list[dict[str, Any]]) -> dict[str, Any]:
        try:
            rows, mapping = map_events_to_behavior_rows(events, account_user_id)
            if not rows:
                return {"status": "invalid_input", "reason": "No attributable supported behavior events in the analysis window.", "diagnostics": mapping}
        except EventMappingError as exc:
            return {"status": "invalid_input", "reason": str(exc), "diagnostics": {}}

        try:
            model_state = self._load()
        except Exception as exc:
            return {"status": "model_unavailable", "reason": str(exc), "diagnostics": mapping,
                    "checkpoint": str(CHECKPOINT_REL)}

        try:
            import pandas as pd
            from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES
            from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
            from src.graph_representation.feature_encoder import BehaviorFeatureEncoder
            from src.graph_representation.hetero_converter import HeterogeneousGraphConverter
            from src.sampling import HeteroGraphSampler, SamplingConfig

            frame = pd.DataFrame(rows)
            graph_nx = HeterogeneousBehaviorGraphBuilder().ingest_events_dataframe(frame)
            # The raw behavior schema requires device_id. Since the web demo
            # collects no device identifier, remove its <UNK> placeholder before
            # the encoder computes unique-device-count structural features.
            for _, attributes in graph_nx.nodes(data=True):
                attributes["device_ids"] = [value for value in attributes.get("device_ids", []) if value != "<UNK>"]
                attributes["actor_ids"] = [value for value in attributes.get("actor_ids", []) if value != "<UNK>"]
            bundle = HeterogeneousGraphConverter().convert(graph_nx)
            graph = bundle.to_pyg_heterodata(include_reverse_edges=True)
            torch = model_state["torch"]

            # Exact train_jepa.load_graphs preprocessing: zero identity one-hot
            # columns and retain the checkpoint's full, ordered relation metadata.
            encoder = BehaviorFeatureEncoder()
            identity_node_cols = [i for i, name in enumerate(encoder.node_feature_names) if name.startswith("identity:")]
            identity_edge_cols = [i for i, name in enumerate(encoder.edge_feature_names) if name.startswith("identity:")]
            for node_type in CANONICAL_ENTITY_TYPES:
                if node_type not in graph.node_types:
                    raise ValueError(f"Graph converter omitted canonical node type {node_type}")
                if graph[node_type].x.ndim != 2 or graph[node_type].x.shape[1] != 39:
                    raise ValueError(f"Invalid {node_type} feature shape {tuple(graph[node_type].x.shape)}; expected (*, 39)")
                if identity_node_cols:
                    graph[node_type].x[:, identity_node_cols] = 0
            for edge_type in graph.edge_types:
                if hasattr(graph[edge_type], "edge_attr") and identity_edge_cols:
                    graph[edge_type].edge_attr[:, identity_edge_cols] = 0

            expected_edge_types = model_state["edge_types"]
            unexpected = sorted(set(graph.edge_types) - set(expected_edge_types))
            if unexpected:
                raise ValueError(f"Website graph produced relation types absent from the trained HGT metadata: {unexpected}")
            padded_edge_types = []
            for edge_type in expected_edge_types:
                if edge_type not in graph.edge_types:
                    graph[edge_type].edge_index = torch.empty((2, 0), dtype=torch.long)
                    padded_edge_types.append(list(edge_type))
            mapping["padded_edge_types"] = padded_edge_types

            sampler = HeteroGraphSampler(SamplingConfig(strategy="att_lpa", seed=42))
            sampled = sampler.sample(graph)
            if not sampled.leakage_check_passed:
                return {"status": "uncertain", "reason": "Context/target leakage validation did not pass.", "diagnostics": mapping}
            with torch.inference_mode():
                outputs = model_state["model"].forward_from_sample(sampled)
                loss_result = outputs["loss_result"]
                if not loss_result.valid or loss_result.loss is None:
                    return {"status": "uncertain", "reason": f"JEPA prediction loss is invalid: {loss_result.status}", "diagnostics": mapping}
                context_embeddings = model_state["pair"].encode_context(sampled.context_data)
                account_process_id = f"securecredits:account_endpoint:{account_user_id}"
                account_system_id = f"securecredits:account:{account_user_id}"
                scoring_type = None
                scoring_ids = []
                scoring_embeddings = None
                for candidate_type, candidate_id in (("Process", account_process_id), ("System", account_system_id)):
                    candidate_embeddings = context_embeddings.get(candidate_type)
                    candidate_ids = sampled.context_node_ids.get(candidate_type, [])
                    if candidate_embeddings is None or candidate_embeddings.shape[0] != len(candidate_ids):
                        continue
                    candidate_matches = [i for i, node_id in enumerate(candidate_ids) if str(node_id) == candidate_id]
                    if candidate_matches:
                        scoring_type = candidate_type
                        scoring_ids = candidate_ids
                        scoring_embeddings = candidate_embeddings
                        matched = candidate_matches
                        break
                if scoring_type is None or scoring_embeddings is None:
                    return {"status": "uncertain", "reason": "Neither the account-bound Process proxy nor account System node was selected into the trained sampler's context view.",
                            "diagnostics": {**mapping, "context_node_ids": sampled.context_node_ids,
                                            "checkpoint": str(CHECKPOINT_REL),
                                            "checkpoint_epoch": model_state["checkpoint_epoch"],
                                            "checkpoint_sha256": model_state["checkpoint_sha256"]}}
                idx = matched[0]
                latent = scoring_embeddings[idx:idx + 1]
                threat = float(model_state["threat_head"].score(latent)[0].item())
                identity_probs = model_state["identity_head"].score(latent)[0]
                # SecureCredits accounts are human demo users; H is the existing
                # trained-head class index. Input identity one-hots remain scrubbed.
                claimed_class = torch.zeros((1,), dtype=torch.long)
                assurance = float(model_state["assurance_engine"](latent, claimed_class)[0].item())
                loss = float(loss_result.loss.item())
                values = (threat, assurance, loss, *(float(x) for x in identity_probs.tolist()))
                if not all(math.isfinite(value) for value in values) or not 0.0 <= threat <= 1.0 or not 0.0 <= assurance <= 1.0:
                    return {"status": "uncertain", "reason": "Actual model output contains a non-finite or out-of-range value.", "diagnostics": mapping}
                return {
                    "status": "scored",
                    "threat_score": threat,
                    "predicted_class": int(threat >= 0.5),
                    "threat_threshold": 0.5,
                    "identity_probabilities": {"H": float(identity_probs[0].item()), "M": float(identity_probs[1].item()), "HM": float(identity_probs[2].item())},
                    "assurance_score": assurance,
                    "scored_node_type": scoring_type,
                    "scored_node_id": str(scoring_ids[idx]),
                    "jepa_prediction_loss": loss,
                    "checkpoint": str(CHECKPOINT_REL),
                    "checkpoint_epoch": model_state["checkpoint_epoch"],
                    "checkpoint_sha256": model_state["checkpoint_sha256"],
                    "governance_heads": str(HEADS_REL),
                    "governance_heads_sha256": model_state["heads_sha256"],
                    "checkpoint_metadata_present": model_state["checkpoint_metadata_present"],
                    "graph": {
                        "nodes": int(sum(graph[node_type].num_nodes for node_type in graph.node_types)),
                        "edges": int(sum(graph[edge_type].edge_index.shape[1] for edge_type in graph.edge_types)),
                        "context_nodes": int(sum(sampled.context_node_counts.values())),
                        "target_nodes": int(sum(sampled.target_node_counts.values())),
                        "context_node_ids": sampled.context_node_ids,
                        "target_node_ids": sampled.target_node_ids,
                        "leakage_check_passed": sampled.leakage_check_passed,
                    },
                    "diagnostics": mapping,
                    "limitations": [
                        "The checkpoint was trained on synthetic endpoint/process graphs, not SecureCredits finance events; this mapping is out-of-domain and uncalibrated.",
                        "The legacy checkpoint has no model_metadata fingerprint; relation ordering is reconstructed from the original medium train/validation/test CSVs.",
                        "The existing HGT encoder does not consume action, payload, or edge_attr features; website action and transfer amount are not modeled directly.",
                        "RO-TDM thresholds are experimental demo settings, not scientifically validated operating points.",
                    ],
                }
        except (ImportError, OSError) as exc:
            return {"status": "model_unavailable", "reason": f"{type(exc).__name__}: {exc}", "diagnostics": mapping,
                    "checkpoint": str(CHECKPOINT_REL)}
        except (ValueError, KeyError, TypeError) as exc:
            return {"status": "invalid_input", "reason": f"{type(exc).__name__}: {exc}", "diagnostics": mapping}
        except Exception as exc:
            return {"status": "uncertain", "reason": f"Inference did not produce a usable decision: {type(exc).__name__}: {exc}",
                    "diagnostics": mapping, "checkpoint": str(CHECKPOINT_REL)}

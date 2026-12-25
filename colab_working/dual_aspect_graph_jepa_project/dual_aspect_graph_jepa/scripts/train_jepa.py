"""Pretrain Graph-JEPA on a prepared expanded dataset (local CPU or Kaggle GPU).

Example:
    python scripts/train_jepa.py --scale small --epochs 1 --samples-per-epoch 2
"""

import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph_ingestion.graph_builder import HeterogeneousBehaviorGraphBuilder
from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES
from src.graph_representation.hetero_converter import HeterogeneousGraphConverter
from src.graph_representation.feature_encoder import BehaviorFeatureEncoder
from src.models import (
    BehavioralIdentityHead,
    BehavioralIdentityAssuranceEngine,
    BehavioralThreatHead,
    ContextTargetEncoderPair,
    GraphJEPAModule,
    HeteroEncoderConfig,
    JEPAPredictorConfig,
)
from src.sampling import SamplingConfig
from src.training import GraphJEPATrainer, TrainingConfig


def load_graphs(csv_paths):
    converter = HeterogeneousGraphConverter()
    graphs = []
    targets = []
    encoder = BehaviorFeatureEncoder()
    identity_node_cols = [
        idx for idx, name in enumerate(encoder.node_feature_names)
        if name.startswith("identity:")
    ]
    identity_edge_cols = [
        idx for idx, name in enumerate(encoder.edge_feature_names)
        if name.startswith("identity:")
    ]
    for path in sorted(csv_paths):
        frame = pd.read_csv(path)
        nx_graph = HeterogeneousBehaviorGraphBuilder().ingest_events_dataframe(frame)
        bundle = converter.convert(nx_graph)
        graph = bundle.to_pyg_heterodata(include_reverse_edges=True)
        graph_targets = {}
        identity_map = {"Human": 0, "Machine": 1, "Hybrid": 2}
        for node_type in CANONICAL_ENTITY_TYPES:
            # Identity category is a downstream label. Remove its explicit
            # one-hot columns from model inputs to avoid identity-label leakage.
            if identity_node_cols:
                graph[node_type].x[:, identity_node_cols] = 0
            metadata = bundle.node_metadata_dict[node_type]
            identity_y = []
            for item in metadata:
                identities = [x for x in item.get("identity_types", []) if x in identity_map]
                if identities:
                    selected = Counter(identities).most_common(1)[0][0]
                    identity_y.append(identity_map[selected])
                else:
                    identity_y.append(-1)
            graph_targets[node_type] = {
                "threat": torch.as_tensor(bundle.node_labels_dict[node_type], dtype=torch.long),
                "identity": torch.tensor(identity_y, dtype=torch.long),
            }
        for edge_type in graph.edge_types:
            if hasattr(graph[edge_type], "edge_attr") and identity_edge_cols:
                graph[edge_type].edge_attr[:, identity_edge_cols] = 0
        graphs.append(graph)
        targets.append(graph_targets)
    if not graphs:
        raise FileNotFoundError("No run CSV files found for the requested split")

    # The HGT layer has fixed metadata. Expanded runs can omit rare relation
    # triplets, so align each graph to the union and represent absent relations
    # as empty edge stores before training/validation.
    edge_types = sorted({edge_type for graph in graphs for edge_type in graph.edge_types})
    for graph in graphs:
        for edge_type in edge_types:
            if edge_type not in graph.edge_types:
                graph[edge_type].edge_index = torch.empty((2, 0), dtype=torch.long)
    return graphs, edge_types, targets


def _macro_f1(labels, predictions, class_ids):
    scores = []
    for class_id in class_ids:
        tp = int(((labels == class_id) & (predictions == class_id)).sum())
        fp = int(((labels != class_id) & (predictions == class_id)).sum())
        fn = int(((labels == class_id) & (predictions != class_id)).sum())
        denom = 2 * tp + fp + fn
        scores.append((2 * tp / denom) if denom else 0.0)
    return sum(scores) / len(scores)


def fit_governance_heads(model, train_graphs, train_targets, test_graphs,
                         test_targets, device, output_dir, epochs, seed):
    """Fit node-level threat and identity probes and score held-out simulation runs."""
    torch.manual_seed(seed)
    model.eval()
    with torch.no_grad():
        def collect_nodes(graphs, target_groups):
            latent_parts, threat_parts, identity_parts = [], [], []
            for graph, target_group in zip(graphs, target_groups):
                graph = graph.clone().to(device)
                embeddings = model.encoder_pair.encode_context(graph)
                for node_type in CANONICAL_ENTITY_TYPES:
                    node_count = embeddings[node_type].shape[0]
                    if not node_count:
                        continue
                    latent_parts.append(embeddings[node_type].detach())
                    threat_parts.append(target_group[node_type]["threat"].to(device))
                    identity_parts.append(target_group[node_type]["identity"].to(device))
            return (
                torch.cat(latent_parts), torch.cat(threat_parts),
                torch.cat(identity_parts),
            )

        x_train, y_train_threat, y_train_identity = collect_nodes(train_graphs, train_targets)
        x_test, y_test_threat, y_test_identity = collect_nodes(test_graphs, test_targets)
    identity_train_mask = y_train_identity >= 0
    identity_test_mask = y_test_identity >= 0
    if not len(x_train) or not len(x_test) or not identity_train_mask.any() or not identity_test_mask.any():
        raise ValueError("Downstream heads require labeled train and test nodes")

    threat_head = BehavioralThreatHead(x_train.shape[-1]).to(device)
    identity_head = BehavioralIdentityHead(x_train.shape[-1]).to(device)
    threat_opt = torch.optim.AdamW(threat_head.parameters(), lr=1e-2, weight_decay=1e-3)
    identity_opt = torch.optim.AdamW(identity_head.parameters(), lr=1e-2, weight_decay=1e-3)
    threat_counts = torch.bincount(y_train_threat, minlength=2).float()
    pos_weight = (threat_counts[0] / threat_counts[1].clamp_min(1)).view(1)
    identity_counts = torch.bincount(y_train_identity[identity_train_mask], minlength=3).float()
    identity_weights = identity_counts.sum() / (3 * identity_counts.clamp_min(1))
    for _ in range(epochs):
        threat_head.train()
        identity_head.train()
        threat_opt.zero_grad(set_to_none=True)
        identity_opt.zero_grad(set_to_none=True)
        threat_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            threat_head(x_train), y_train_threat.float(), pos_weight=pos_weight
        )
        identity_loss = torch.nn.functional.cross_entropy(
            identity_head(x_train[identity_train_mask]),
            y_train_identity[identity_train_mask],
            weight=identity_weights,
        )
        (threat_loss + identity_loss).backward()
        threat_opt.step()
        identity_opt.step()

    threat_head.eval()
    identity_head.eval()
    assurance_engine = BehavioralIdentityAssuranceEngine(identity_head, threat_head)
    with torch.no_grad():
        threat_scores = threat_head.score(x_test)
        identity_probabilities = identity_head.score(x_test[identity_test_mask])
        threat_pred = (threat_scores >= 0.5).long()
        identity_test_labels = y_test_identity[identity_test_mask]
        identity_pred = identity_probabilities.argmax(dim=-1)
        identity_assurance_scores = assurance_engine(
            x_test[identity_test_mask], identity_test_labels
        )
        results = {
            "test_runs": len(test_graphs),
            "test_nodes": len(x_test),
            "threat_accuracy": float((threat_pred == y_test_threat.long()).float().mean()),
            "threat_macro_f1": _macro_f1(y_test_threat, threat_pred, (0, 1)),
            "identity_accuracy": float((identity_pred == identity_test_labels).float().mean()),
            "identity_macro_f1": _macro_f1(identity_test_labels, identity_pred, (0, 1, 2)),
            "identity_assurance_score_mean": float(identity_assurance_scores.mean()),
            "threat_positive_test_nodes": int(y_test_threat.sum().item()),
            "identity_labeled_test_nodes": int(identity_test_mask.sum().item()),
            "identity_classes": list(BehavioralIdentityHead.IDENTITY_CLASSES),
            "identity_input_columns_masked": True,
            "limitation": "Node-level probes on synthetic nodes; result generalization depends on independent run splits and requires external data.",
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"threat_head": threat_head.state_dict(),
                "identity_head": identity_head.state_dict()}, output_dir / "governance_heads.pt")
    (output_dir / "downstream_metrics.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Downstream held-out run metrics: {json.dumps(results, sort_keys=True)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "expanded_v12")
    parser.add_argument("--scale", choices=("small", "medium", "large"), default="small")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples-per-epoch", type=int, default=4)
    parser.add_argument("--head-epochs", type=int, default=50)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "jepa")
    args = parser.parse_args()

    dataset_dir = args.data_dir / args.scale
    train_graphs, edge_types, train_targets = load_graphs((dataset_dir / "train").glob("*.csv"))
    val_graphs, val_edge_types, _ = load_graphs((dataset_dir / "val").glob("*.csv"))
    test_graphs, test_edge_types, test_targets = load_graphs((dataset_dir / "test").glob("*.csv"))
    edge_types = sorted(set(edge_types).union(val_edge_types, test_edge_types))
    for graph in train_graphs + val_graphs + test_graphs:
        for edge_type in edge_types:
            if edge_type not in graph.edge_types:
                graph[edge_type].edge_index = torch.empty((2, 0), dtype=torch.long)
    metadata = (list(CANONICAL_ENTITY_TYPES), edge_types)

    encoder_config = HeteroEncoderConfig(
        input_dim=39, hidden_dim=32, num_layers=2, num_heads=2, dropout=0.1,
    )
    encoders = ContextTargetEncoderPair(metadata=metadata, config=encoder_config)
    model = GraphJEPAModule(
        encoder_pair=encoders,
        predictor_config=JEPAPredictorConfig(
            latent_dim=len(CANONICAL_ENTITY_TYPES) * encoder_config.hidden_dim
            + len(CANONICAL_ENTITY_TYPES),
            hidden_dim=128,
            num_layers=2,
            dropout=0.1,
        ),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = TrainingConfig(
        epochs=args.epochs,
        samples_per_epoch=args.samples_per_epoch,
        device=args.device,
        seed=args.seed,
        checkpoint_dir=str(args.output_dir / "checkpoints"),
        log_dir=str(args.output_dir / "logs"),
        save_every_epochs=1,
        log_to_console=True,
    )
    sampler_config = SamplingConfig(strategy="att_lpa", seed=args.seed)
    trainer = GraphJEPATrainer(model, config, sampling_config=sampler_config)
    history = trainer.fit(train_graphs, val_graphs)
    print(f"Training completed on {config.device}; train runs={len(train_graphs)}, "
          f"validation runs={len(val_graphs)}")
    for epoch in history:
        print(f"epoch={epoch.epoch} train_loss={epoch.train_loss} val_loss={epoch.val_loss} "
              f"valid_samples={epoch.train_valid_samples}")
    fit_governance_heads(
        model, train_graphs, train_targets, test_graphs, test_targets,
        trainer.device, args.output_dir, args.head_epochs, args.seed,
    )


if __name__ == "__main__":
    main()

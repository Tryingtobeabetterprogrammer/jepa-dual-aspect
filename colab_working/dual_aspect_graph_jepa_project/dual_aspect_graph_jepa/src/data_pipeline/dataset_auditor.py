"""
Phase 4.6B Automated Dataset Quality, Diversity & Leakage Auditor.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from src.data_pipeline.split_manager import SplitDatasetResult
from src.graph_ingestion.schema import CANONICAL_ENTITY_TYPES, CONFIRMED_RELATIONS
from src.graph_representation.validator import validate_hetero_bundle


class DatasetAuditor:
    """
    Produces a machine-readable audit dict and human-readable Markdown summary
    checking schema validity, label balance, diversity, duplicates, and split leakage.
    """

    @staticmethod
    def audit(split_result: SplitDatasetResult) -> Dict[str, Any]:
        total_events = 0
        total_normal = 0
        total_suspicious = 0
        total_nodes = 0
        total_edges = 0

        entity_type_counts: Dict[str, int] = {nt: 0 for nt in CANONICAL_ENTITY_TYPES}
        relation_counts: Dict[str, int] = {rel: 0 for rel in CONFIRMED_RELATIONS}

        per_run_stats: Dict[str, Dict[str, Any]] = {}
        per_split_stats: Dict[str, Dict[str, Any]] = {}

        entities_by_split: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
        run_ids_by_split: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
        time_ranges_by_split: Dict[str, List[Tuple[str, str]]] = {
            "train": [], "val": [], "test": []
        }

        duplicate_event_rows = 0
        sparse_windows: List[str] = []
        empty_windows: List[str] = []
        window_signatures: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], List[str]] = {}
        non_finite_count = 0
        schema_errors: List[str] = []
        unique_actions: Set[str] = set()
        unique_scenarios: Set[str] = set()

        for split_name, runs in split_result.runs_by_split.items():
            split_events = 0
            split_normal = 0
            split_susp = 0
            for run in runs:
                run_ids_by_split[split_name].add(run.run_id)
                time_ranges_by_split[split_name].append((run.start_time, run.end_time))
                unique_scenarios.add(run.normal_scenario)
                unique_scenarios.add(run.suspicious_scenario)

                df = run.events_df
                duplicate_event_rows += int(df.duplicated().sum())
                unique_actions.update(df["action"].astype(str).unique().tolist())
                entities_by_split[split_name].update(df["source_id"].astype(str).tolist())
                entities_by_split[split_name].update(df["target_id"].astype(str).tolist())

                total_events += run.num_events
                total_normal += run.num_normal
                total_suspicious += run.num_suspicious
                split_events += run.num_events
                split_normal += run.num_normal
                split_susp += run.num_suspicious

                per_run_stats[run.run_id] = {
                    "split": split_name,
                    "seed": run.run_seed,
                    "events": run.num_events,
                    "normal": run.num_normal,
                    "suspicious": run.num_suspicious,
                    "suspicious_ratio": round(run.num_suspicious / max(1, run.num_events), 4),
                    "normal_scenario": run.normal_scenario,
                    "suspicious_scenario": run.suspicious_scenario,
                }

            ds = split_result.datasets_by_split[split_name]
            split_nodes = 0
            split_edges = 0
            for sample in ds.samples:
                b = sample.bundle
                try:
                    validate_hetero_bundle(b)
                except Exception as exc:
                    schema_errors.append(f"{sample.sample_id}: {exc}")

                win_nodes = 0
                node_sig = []
                for nt in CANONICAL_ENTITY_TYPES:
                    c = len(b.idx_to_node_id.get(nt, []))
                    entity_type_counts[nt] += c
                    win_nodes += c
                    node_sig.append(c)
                    if not np.isfinite(b.x_dict[nt]).all():
                        non_finite_count += 1

                win_edges = 0
                rel_sig_map = {r: 0 for r in CONFIRMED_RELATIONS}
                for etype, ei in b.edge_index_dict.items():
                    ec = int(ei.shape[1])
                    win_edges += ec
                    rel_sig_map[etype[1]] = rel_sig_map.get(etype[1], 0) + ec
                    relation_counts[etype[1]] = relation_counts.get(etype[1], 0) + ec
                    if not np.isfinite(b.edge_attr_dict[etype]).all():
                        non_finite_count += 1

                if win_nodes == 0 or win_edges == 0:
                    empty_windows.append(sample.sample_id)
                elif win_nodes < 5 or win_edges < 5:
                    sparse_windows.append(sample.sample_id)

                sig = (
                    tuple(node_sig),
                    tuple(rel_sig_map[r] for r in CONFIRMED_RELATIONS),
                )
                window_signatures.setdefault(sig, []).append(sample.sample_id)

                split_nodes += win_nodes
                split_edges += win_edges
                total_nodes += win_nodes
                total_edges += win_edges

            per_split_stats[split_name] = {
                "num_runs": len(runs),
                "num_windows": len(ds.samples),
                "events": split_events,
                "normal": split_normal,
                "suspicious": split_susp,
                "suspicious_ratio": round(split_susp / max(1, split_events), 4),
                "window_node_instances": split_nodes,
                "window_edge_instances": split_edges,
            }

        entity_overlap = {
            "train_val": len(entities_by_split["train"] & entities_by_split["val"]),
            "train_test": len(entities_by_split["train"] & entities_by_split["test"]),
            "val_test": len(entities_by_split["val"] & entities_by_split["test"]),
        }
        run_overlap = {
            "train_val": len(run_ids_by_split["train"] & run_ids_by_split["val"]),
            "train_test": len(run_ids_by_split["train"] & run_ids_by_split["test"]),
            "val_test": len(run_ids_by_split["val"] & run_ids_by_split["test"]),
        }

        # Temporal overlap check across splits
        temporal_overlaps = 0
        for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
            for a_start, a_end in time_ranges_by_split[s1]:
                for b_start, b_end in time_ranges_by_split[s2]:
                    if not (a_end < b_start or b_end < a_start):
                        temporal_overlaps += 1

        near_duplicate_sig_groups = sum(1 for v in window_signatures.values() if len(v) > 1)
        total_windows = sum(len(ds.samples) for ds in split_result.datasets_by_split.values())

        report = {
            "scale_name": split_result.manifest["scale_name"],
            "total_events": total_events,
            "total_normal": total_normal,
            "total_suspicious": total_suspicious,
            "class_imbalance_suspicious_ratio": round(total_suspicious / max(1, total_events), 4),
            "total_windows": total_windows,
            "total_window_node_instances": total_nodes,
            "total_window_edge_instances": total_edges,
            "entity_type_counts": entity_type_counts,
            "relation_counts": relation_counts,
            "per_split_stats": per_split_stats,
            "per_run_stats": per_run_stats,
            "empty_window_count": len(empty_windows),
            "sparse_window_count": len(sparse_windows),
            "duplicate_event_rows": duplicate_event_rows,
            "near_duplicate_window_signature_groups": near_duplicate_sig_groups,
            "entity_id_overlap_across_splits": entity_overlap,
            "run_overlap_across_splits": run_overlap,
            "temporal_overlap_count": temporal_overlaps,
            "non_finite_tensor_count": non_finite_count,
            "schema_error_count": len(schema_errors),
            "schema_errors": schema_errors,
            "unique_action_count": len(unique_actions),
            "unique_scenario_count": len(unique_scenarios),
            "leakage_free": (
                all(v == 0 for v in entity_overlap.values())
                and all(v == 0 for v in run_overlap.values())
                and temporal_overlaps == 0
                and len(schema_errors) == 0
                and non_finite_count == 0
            ),
        }
        return report

    @staticmethod
    def render_markdown_summary(report: Dict[str, Any]) -> str:
        lines = [
            f"# Dataset Audit Summary ({report['scale_name']})",
            "",
            f"- **Total events**: {report['total_events']} (Normal: {report['total_normal']}, Suspicious: {report['total_suspicious']}, Ratio: {report['class_imbalance_suspicious_ratio']})",
            f"- **Total temporal windows**: {report['total_windows']}",
            f"- **Total window node instances**: {report['total_window_node_instances']}",
            f"- **Total window edge instances**: {report['total_window_edge_instances']}",
            f"- **Leakage-free verified**: {report['leakage_free']}",
            f"- **Entity ID overlap across splits**: {report['entity_id_overlap_across_splits']}",
            f"- **Run overlap across splits**: {report['run_overlap_across_splits']}",
            f"- **Temporal overlaps across splits**: {report['temporal_overlap_count']}",
            f"- **Duplicate event rows**: {report['duplicate_event_rows']}",
            f"- **Empty / sparse windows**: {report['empty_window_count']} / {report['sparse_window_count']}",
            f"- **Schema errors / non-finite tensors**: {report['schema_error_count']} / {report['non_finite_tensor_count']}",
            f"- **Scenario / action diversity**: {report['unique_scenario_count']} scenarios, {report['unique_action_count']} unique actions",
            "",
            "## Split Breakdown",
            "",
            "| Split | Runs | Windows | Events | Normal | Suspicious | Susp. Ratio |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for sname, s in report["per_split_stats"].items():
            lines.append(
                f"| {sname} | {s['num_runs']} | {s['num_windows']} | {s['events']} | "
                f"{s['normal']} | {s['suspicious']} | {s['suspicious_ratio']} |"
            )
        return "\n".join(lines) + "\n"

    @classmethod
    def save_reports(cls, report: Dict[str, Any], output_dir: Path) -> Tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "audit_report.json"
        md_path = output_dir / "audit_summary.md"
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        with md_path.open("w", encoding="utf-8") as fh:
            fh.write(cls.render_markdown_summary(report))
        return json_path, md_path

"""
Heterogeneous Behavior Graph Ingestion Engine (Phase 2).
Constructs a typed, attributed NetworkX MultiDiGraph aligned with the 8 canonical
entity types and 12 canonical relations, preserving per-event permissions, integrity,
and synthetic attribution metadata on every behavioral edge.
"""

import networkx as nx
import pandas as pd
from typing import Dict, Any

from src.graph_ingestion.schema import (
    normalize_entity_type,
    validate_events_dataframe,
)


class HeterogeneousBehaviorGraphBuilder:
    def __init__(self):
        # MultiDiGraph preserves multiple temporal/behavioral interactions between identical entities
        self.graph = nx.MultiDiGraph()

    def ingest_csv(self, csv_path: str) -> nx.MultiDiGraph:
        """Loads a behavior events CSV file and ingests it into the graph."""
        df = pd.read_csv(csv_path)
        return self.ingest_events_dataframe(df)

    def _init_or_update_node(
        self,
        node_id: str,
        canonical_type: str,
        subtype: str,
        row: pd.Series,
        is_source: bool,
    ) -> None:
        perm = str(row["permissions"])
        integrity = str(row["integrity_level"])
        actor_id = str(row["actor_id"])
        user_id = str(row["user_id"])
        device_id = str(row["device_id"])
        identity_type = str(row["identity_type"])

        if not self.graph.has_node(node_id):
            node_attrs: Dict[str, Any] = {
                "node_type": canonical_type,
                "entity_subtype": subtype,
                "observed_integrity_levels": [integrity],
                "observed_permissions": [perm],
                "actor_ids": [actor_id],
                "user_ids": [user_id],
                "device_ids": [device_id],
                "identity_types": [identity_type],
                "suspicion_count": 0,
            }
            if is_source or canonical_type == "Process":
                node_attrs["process_id"] = str(row["process_id"])
                node_attrs["parent_process_id"] = str(row["parent_process_id"])
            self.graph.add_node(node_id, **node_attrs)
        else:
            node = self.graph.nodes[node_id]
            for key, val in (
                ("observed_integrity_levels", integrity),
                ("observed_permissions", perm),
                ("actor_ids", actor_id),
                ("user_ids", user_id),
                ("device_ids", device_id),
                ("identity_types", identity_type),
            ):
                if val not in node[key]:
                    node[key].append(val)

    def ingest_events_dataframe(self, df: pd.DataFrame) -> nx.MultiDiGraph:
        """
        Validates and maps behavior event rows into heterogeneous nodes and typed edges.
        Preserves event-specific permissions, integrity_level, and attribution on every edge.
        """
        validate_events_dataframe(df)

        for _, row in df.iterrows():
            src = str(row["source_id"])
            dst = str(row["target_id"])
            src_canon, src_sub = normalize_entity_type(str(row["source_subtype"]))
            dst_canon, dst_sub = normalize_entity_type(str(row["target_subtype"]))
            relation = str(row["relation"])

            self._init_or_update_node(src, src_canon, src_sub, row, is_source=True)
            self._init_or_update_node(dst, dst_canon, dst_sub, row, is_source=False)

            if int(row["is_suspicious"]) == 1:
                self.graph.nodes[src]["suspicion_count"] += 1
                self.graph.nodes[dst]["suspicion_count"] += 1

            # Per-event behavioral, permission, integrity, and attribution metadata
            edge_attributes = {
                "relation": relation,
                "event_category": str(row["event_category"]),
                "action": str(row["action"]),
                "timestamp": str(row["timestamp"]),
                "permissions": str(row["permissions"]),
                "integrity_level": str(row["integrity_level"]),
                "payload_bytes": int(row["payload_bytes"]),
                "is_suspicious": int(row["is_suspicious"]),
                "risk_score": float(row["risk_score"]),
                "details": str(row["details"]),
                # Attribution context preserved per event
                "actor_id": str(row["actor_id"]),
                "user_id": str(row["user_id"]),
                "device_id": str(row["device_id"]),
                "process_id": str(row["process_id"]),
                "parent_process_id": str(row["parent_process_id"]),
                "identity_type": str(row["identity_type"]),
            }

            self.graph.add_edge(src, dst, **edge_attributes)

        return self.graph

    def get_summary_statistics(self) -> Dict[str, Any]:
        """
        Calculates heterogeneous graph distribution, node categories, and risk density.
        """
        node_type_counts: Dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            ntype = data.get("node_type", "Unknown")
            node_type_counts[ntype] = node_type_counts.get(ntype, 0) + 1

        relation_counts: Dict[str, int] = {}
        suspicious_edges = 0
        for _, _, data in self.graph.edges(data=True):
            rel = data.get("relation", "Unknown")
            relation_counts[rel] = relation_counts.get(rel, 0) + 1
            if data.get("is_suspicious", 0) == 1:
                suspicious_edges += 1

        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "node_type_distribution": node_type_counts,
            "relation_distribution": relation_counts,
            "suspicious_edges_count": suspicious_edges,
            "normal_edges_count": self.graph.number_of_edges() - suspicious_edges,
            "graph_density": nx.density(self.graph),
        }

"""
Formal Graph Schema Specification for Dual-Aspect Graph-JEPA (Phase 2).
Authoritative canonical entity types are derived from the project synopsis.
"""

from typing import Dict, List, Set, Tuple, Any
import pandas as pd
import networkx as nx

# ---------------------------------------------------------------------------
# 1. Canonical Entity Types (8/8 confirmed by project synopsis)
# ---------------------------------------------------------------------------
CANONICAL_ENTITY_TYPES: Tuple[str, ...] = (
    "Process",
    "File",
    "Network",
    "Registry",
    "Memory",
    "Mutex",
    "Attribute",
    "System",
)

# Maps detailed subtypes or legacy labels to canonical entity types
ENTITY_TYPE_ALIASES: Dict[str, str] = {
    "Process": "Process",
    "File": "File",
    "Network": "Network",
    "NetworkEndpoint": "Network",
    "Registry": "Registry",
    "RegistryKey": "Registry",
    "Memory": "Memory",
    "MemoryRegion": "Memory",
    "Mutex": "Mutex",
    "Attribute": "Attribute",
    "PrivilegeAttribute": "Attribute",
    "SecurityAttribute": "Attribute",
    "System": "System",
    "SystemAPI": "System",
}

# ---------------------------------------------------------------------------
# 2. Relation Types: ten named in the initial implementation plus two
# human/AI collaboration relations adopted to meet the synopsis' 12-relation target.
# ---------------------------------------------------------------------------
EXPECTED_RELATION_COUNT: int = 12

CONFIRMED_RELATIONS: Tuple[str, ...] = (
    "SPAWNS",
    "READS_FILE",
    "WRITES_FILE",
    "CONNECTS_TO",
    "QUERIES_REGISTRY",
    "SETS_REGISTRY",
    "ALLOCATES_MEMORY",
    "INJECTS_MEMORY",
    "CREATES_MUTEX",
    "CALLS_API",
    "SUPERVISES",
    "DELEGATES_TO",
)

ADDED_COLLABORATION_RELATIONS: Tuple[str, ...] = ("SUPERVISES", "DELEGATES_TO")

# ---------------------------------------------------------------------------
# 3. Behavioral Event Categories (7 core categories)
# ---------------------------------------------------------------------------
REQUIRED_EVENT_CATEGORIES: Tuple[str, ...] = (
    "process_creation",
    "file_access",
    "network_connection",
    "registry_operation",
    "memory_activity",
    "mutex_operation",
    "system_interaction",
)

# ---------------------------------------------------------------------------
# 4. Required Event Columns (Behavioral + Attribution + Permission Context)
# ---------------------------------------------------------------------------
REQUIRED_COLUMNS: Tuple[str, ...] = (
    "timestamp",
    "event_category",
    "source_id",
    "source_type",
    "source_subtype",
    "target_id",
    "target_type",
    "target_subtype",
    "relation",
    "action",
    "integrity_level",
    "permissions",
    "payload_bytes",
    "is_suspicious",
    "risk_score",
    "details",
    # Synthetic attribution context
    "actor_id",
    "user_id",
    "device_id",
    "process_id",
    "parent_process_id",
    "identity_type",
)

VALID_IDENTITY_TYPES: Set[str] = {"Human", "Machine", "Hybrid"}


def normalize_entity_type(raw_type: str) -> Tuple[str, str]:
    """
    Normalizes an entity type or subtype into (canonical_type, subtype).
    Raises ValueError if the type cannot be mapped to one of the 8 canonical types.
    """
    if raw_type not in ENTITY_TYPE_ALIASES:
        raise ValueError(
            f"Unknown entity type '{raw_type}'. Must map to one of {CANONICAL_ENTITY_TYPES}."
        )
    return ENTITY_TYPE_ALIASES[raw_type], raw_type


def validate_events_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Validates a simulated or loaded behavior events DataFrame against the Phase 2 schema.
    Raises ValueError on schema violations; returns a summary dict when valid.
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Events DataFrame is empty.")

    null_counts = df[list(REQUIRED_COLUMNS)].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(f"Null values found in required columns: {cols_with_nulls}")

    # Validate canonical entity types
    observed_types = set(df["source_type"]).union(set(df["target_type"]))
    invalid_types = observed_types - set(CANONICAL_ENTITY_TYPES)
    if invalid_types:
        raise ValueError(f"Non-canonical entity types found: {invalid_types}")

    # Validate relations
    observed_relations = set(df["relation"])
    invalid_relations = observed_relations - set(CONFIRMED_RELATIONS)
    if invalid_relations:
        raise ValueError(f"Unrecognized relation types found: {invalid_relations}")

    # Validate event categories
    observed_categories = set(df["event_category"])
    invalid_categories = observed_categories - set(REQUIRED_EVENT_CATEGORIES)
    if invalid_categories:
        raise ValueError(f"Unrecognized event categories found: {invalid_categories}")

    # Validate identity types
    observed_identities = set(df["identity_type"])
    invalid_identities = observed_identities - VALID_IDENTITY_TYPES
    if invalid_identities:
        raise ValueError(f"Invalid identity_type values: {invalid_identities}")

    # Validate non-empty IDs
    for col in ("source_id", "target_id", "actor_id", "user_id", "device_id"):
        if (df[col].astype(str).str.strip() == "").any():
            raise ValueError(f"Empty identifier detected in column '{col}'.")

    return {
        "row_count": len(df),
        "canonical_entity_types_present": sorted(observed_types),
        "relations_present": sorted(observed_relations),
        "categories_present": sorted(observed_categories),
        "identity_types_present": sorted(observed_identities),
    }


def add_synthetic_collaboration_events(df: pd.DataFrame) -> pd.DataFrame:
    """Add two schema-valid operator/agent interaction events per simulation run.

    The synopsis requires twelve relations but names only ten in the existing
    codebase. This project adopts SUPERVISES and DELEGATES_TO as explicit
    human/AI collaboration relations. They are modeled between process nodes
    because the canonical graph schema intentionally has no separate Actor type.
    """
    if df.empty:
        return df.copy()
    process_ids = sorted(set(
        df.loc[df["source_type"] == "Process", "source_id"].astype(str).tolist()
        + df.loc[df["target_type"] == "Process", "target_id"].astype(str).tolist()
    ))
    if len(process_ids) < 2:
        return df.copy()

    source_id, target_id = process_ids[:2]
    base = df.iloc[0].to_dict()
    timestamp = pd.to_datetime(df["timestamp"]).max()
    rows = []
    for offset, (relation, action, identity_type, details) in enumerate((
        ("SUPERVISES", "supervise_ai_agent", "Human",
         "Synthetic operator supervision of an autonomous agent process"),
        ("DELEGATES_TO", "delegate_task_to_agent", "Hybrid",
         "Synthetic human-AI task delegation to an agent process"),
    ), start=1):
        row = dict(base)
        row.update({
            "timestamp": (timestamp + pd.Timedelta(seconds=offset)).strftime("%Y-%m-%d %H:%M:%S"),
            "event_category": "system_interaction",
            "source_id": source_id,
            "source_type": "Process",
            "source_subtype": "Process",
            "target_id": target_id,
            "target_type": "Process",
            "target_subtype": "Process",
            "relation": relation,
            "action": action,
            "permissions": "Execute",
            "payload_bytes": 0,
            "is_suspicious": 0,
            "risk_score": 0.02,
            "details": details,
            "identity_type": identity_type,
        })
        rows.append(row)
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True).sort_values(
        "timestamp"
    ).reset_index(drop=True)


def validate_graph(graph: nx.MultiDiGraph) -> Dict[str, Any]:
    """
    Validates that a constructed NetworkX MultiDiGraph preserves canonical types,
    per-edge permissions/integrity, and attribution metadata.
    """
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise ValueError("Graph must contain at least one node and one edge.")

    node_types = set()
    for node_id, data in graph.nodes(data=True):
        if not node_id or not isinstance(node_id, str):
            raise ValueError(f"Invalid node ID: {node_id!r}")
        ntype = data.get("node_type")
        if ntype not in CANONICAL_ENTITY_TYPES:
            raise ValueError(f"Node '{node_id}' has invalid canonical node_type: {ntype!r}")
        node_types.add(ntype)

    required_edge_keys = {
        "relation",
        "event_category",
        "action",
        "timestamp",
        "payload_bytes",
        "is_suspicious",
        "risk_score",
        "details",
        "permissions",
        "integrity_level",
        "actor_id",
        "user_id",
        "device_id",
        "process_id",
        "parent_process_id",
        "identity_type",
    }

    relations = set()
    for u, v, data in graph.edges(data=True):
        missing = required_edge_keys - set(data.keys())
        if missing:
            raise ValueError(f"Edge ({u} -> {v}) missing required attributes: {missing}")
        rel = data["relation"]
        if rel not in CONFIRMED_RELATIONS:
            raise ValueError(f"Edge ({u} -> {v}) has invalid relation: {rel!r}")
        relations.add(rel)

    return {
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "canonical_node_types": sorted(node_types),
        "relations": sorted(relations),
    }


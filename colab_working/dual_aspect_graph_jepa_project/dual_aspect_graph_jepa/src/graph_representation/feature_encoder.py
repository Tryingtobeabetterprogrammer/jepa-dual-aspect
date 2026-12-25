"""
Feature Engineering & Leakage-Safe Encoding for Phase 3 Heterogeneous Graphs.

Design rules enforced here:
- Categorical attributes use deterministic vocabularies with explicit '<UNK>' fallback
  (null/empty values are mapped safely to '<UNK>').
- Numerical attributes (e.g., payload_bytes, degree) are normalized cleanly without
  consulting target labels (`is_suspicious` or `risk_score`).
- Invalid scaling parameters (`max_log_payload <= 0` or non-finite), Inf inputs, and
  unparseable numeric strings raise ValueError immediately.
- Missing/null/negative `payload_bytes` are either rejected (`strict_numeric=True`) or
  sanitized to `0.0` with an explicit RuntimeWarning and tracked counter (`strict_numeric=False`).
- Temporal features (cyclical hour-of-day, elapsed time since graph start) are computed
  causally without future-event leakage.
- Raw identifiers (node_id, actor_id, user_id, device_id, pid) are NEVER used directly
  as predictive numeric values.
- Target labels (`is_suspicious`, `risk_score`) are strictly excluded from all input features.
"""

from datetime import datetime
import math
from typing import Any, Dict, Iterable, List, Optional, Tuple
import warnings
import networkx as nx
import numpy as np

from src.graph_ingestion.schema import CONFIRMED_RELATIONS, REQUIRED_EVENT_CATEGORIES

# Deterministic categorical vocabularies (index 0 reserved for '<UNK>')
UNK_TOKEN = "<UNK>"

SUBTYPE_VOCAB: Tuple[str, ...] = (
    UNK_TOKEN,
    "Process",
    "File",
    "Network",
    "NetworkEndpoint",
    "Registry",
    "RegistryKey",
    "Memory",
    "MemoryRegion",
    "Mutex",
    "Attribute",
    "SecurityAttribute",
    "PrivilegeAttribute",
    "System",
    "SystemAPI",
)

INTEGRITY_VOCAB: Tuple[str, ...] = (
    UNK_TOKEN,
    "Low",
    "Medium",
    "High",
    "System",
)

PERMISSION_VOCAB: Tuple[str, ...] = (
    UNK_TOKEN,
    "Default",
    "Read",
    "Write",
    "Execute",
    "ReadWrite",
    "WriteDelete",
    "WriteExecute",
    "NetworkAccess",
    "Synchronize",
    "FullControl",
)

IDENTITY_TYPE_VOCAB: Tuple[str, ...] = (
    UNK_TOKEN,
    "Human",
    "Machine",
    "Hybrid",
)

EVENT_CATEGORY_VOCAB: Tuple[str, ...] = (UNK_TOKEN,) + REQUIRED_EVENT_CATEGORIES
RELATION_VOCAB: Tuple[str, ...] = (UNK_TOKEN,) + CONFIRMED_RELATIONS


def _build_lookup(vocab: Tuple[str, ...]) -> Dict[str, int]:
    return {token: idx for idx, token in enumerate(vocab)}


def _clean_categorical(value: Any) -> str:
    if value is None:
        return UNK_TOKEN
    if isinstance(value, float) and math.isnan(value):
        return UNK_TOKEN
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return UNK_TOKEN
    return text


def _multi_hot(values: Optional[Iterable[Any]], lookup: Dict[str, int]) -> np.ndarray:
    vec = np.zeros(len(lookup), dtype=np.float32)
    if values is None:
        vec[0] = 1.0
        return vec
    for val in values:
        idx = lookup.get(_clean_categorical(val), 0)
        vec[idx] = 1.0
    return vec


def _one_hot(value: Any, lookup: Dict[str, int]) -> np.ndarray:
    vec = np.zeros(len(lookup), dtype=np.float32)
    idx = lookup.get(_clean_categorical(value), 0)
    vec[idx] = 1.0
    return vec


def _parse_timestamp(ts_str: str) -> Optional[datetime]:
    cleaned = _clean_categorical(ts_str)
    if cleaned == UNK_TOKEN:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


class BehaviorFeatureEncoder:
    """
    Encodes heterogeneous nodes and edges into fixed-width float32 feature vectors
    while strictly excluding suspicious labels and risk scores from input features.
    """

    def __init__(self, max_log_payload: float = 16.0, strict_numeric: bool = False):
        if isinstance(max_log_payload, bool) or not isinstance(max_log_payload, (int, float)):
            raise ValueError(f"max_log_payload must be a positive finite number, got {max_log_payload!r}.")
        max_log_payload_f = float(max_log_payload)
        if not math.isfinite(max_log_payload_f) or max_log_payload_f <= 0.0:
            raise ValueError(
                f"max_log_payload must be finite and > 0.0, got {max_log_payload!r}."
            )

        self.subtype_lookup = _build_lookup(SUBTYPE_VOCAB)
        self.integrity_lookup = _build_lookup(INTEGRITY_VOCAB)
        self.permission_lookup = _build_lookup(PERMISSION_VOCAB)
        self.identity_lookup = _build_lookup(IDENTITY_TYPE_VOCAB)
        self.category_lookup = _build_lookup(EVENT_CATEGORY_VOCAB)
        self.relation_lookup = _build_lookup(RELATION_VOCAB)
        # log1p(65536) ~= 11.09; 16.0 provides a safe label-independent normalization scale
        self.max_log_payload = max_log_payload_f
        self.strict_numeric = strict_numeric
        self.sanitized_payload_count = 0

    def _safe_payload_bytes(self, rec: Dict[str, Any]) -> float:
        if "payload_bytes" not in rec or rec["payload_bytes"] is None:
            if self.strict_numeric:
                raise ValueError("Missing or null 'payload_bytes' in edge record.")
            self.sanitized_payload_count += 1
            warnings.warn(
                "Missing or null 'payload_bytes' encountered; sanitized to 0.0.",
                RuntimeWarning,
                stacklevel=2,
            )
            return 0.0

        raw_val = rec["payload_bytes"]
        if isinstance(raw_val, bool):
            raise ValueError(f"Invalid boolean 'payload_bytes' value: {raw_val!r}.")

        try:
            num = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric 'payload_bytes' value: {raw_val!r}.") from exc

        if math.isinf(num):
            raise ValueError(f"Infinite 'payload_bytes' value is not allowed: {raw_val!r}.")

        if math.isnan(num):
            if self.strict_numeric:
                raise ValueError("NaN 'payload_bytes' is not allowed when strict_numeric=True.")
            self.sanitized_payload_count += 1
            warnings.warn(
                "NaN 'payload_bytes' encountered; sanitized to 0.0.",
                RuntimeWarning,
                stacklevel=2,
            )
            return 0.0

        if num < 0.0:
            if self.strict_numeric:
                raise ValueError(f"Negative 'payload_bytes' value is not allowed: {num}.")
            self.sanitized_payload_count += 1
            warnings.warn(
                f"Negative 'payload_bytes' ({num}) encountered; clamped to 0.0.",
                RuntimeWarning,
                stacklevel=2,
            )
            return 0.0

        return num

    @property
    def node_feature_names(self) -> List[str]:
        names: List[str] = []
        names.extend([f"subtype:{t}" for t in SUBTYPE_VOCAB])
        names.extend([f"integrity:{t}" for t in INTEGRITY_VOCAB])
        names.extend([f"perm:{t}" for t in PERMISSION_VOCAB])
        names.extend([f"identity:{t}" for t in IDENTITY_TYPE_VOCAB])
        names.extend(
            [
                "struct:in_degree_norm",
                "struct:out_degree_norm",
                "struct:unique_actors_norm",
                "struct:unique_devices_norm",
            ]
        )
        return names

    @property
    def edge_feature_names(self) -> List[str]:
        names: List[str] = []
        names.extend([f"category:{t}" for t in EVENT_CATEGORY_VOCAB])
        names.extend([f"relation:{t}" for t in RELATION_VOCAB])
        names.extend([f"integrity:{t}" for t in INTEGRITY_VOCAB])
        names.extend([f"perm:{t}" for t in PERMISSION_VOCAB])
        names.extend([f"identity:{t}" for t in IDENTITY_TYPE_VOCAB])
        names.extend(
            [
                "num:log_payload_norm",
                "time:hour_sin",
                "time:hour_cos",
                "time:elapsed_hours_from_start",
            ]
        )
        return names

    def encode_node_features(
        self,
        graph: nx.MultiDiGraph,
        node_ids: List[str],
    ) -> np.ndarray:
        """
        Produces a float32 matrix [len(node_ids), node_feat_dim] for a single canonical node type.
        Note: `suspicion_count` is deliberately NOT included to prevent target leakage.
        """
        feat_dim = len(self.node_feature_names)
        if not node_ids:
            return np.zeros((0, feat_dim), dtype=np.float32)

        max_deg = max(1, int(graph.number_of_edges()))
        rows: List[np.ndarray] = []
        for nid in node_ids:
            data = graph.nodes[nid]
            subtype_vec = _one_hot(data.get("entity_subtype", UNK_TOKEN), self.subtype_lookup)
            integrity_vec = _multi_hot(
                data.get("observed_integrity_levels"),
                self.integrity_lookup,
            )
            perm_vec = _multi_hot(
                data.get("observed_permissions"),
                self.permission_lookup,
            )
            identity_vec = _multi_hot(
                data.get("identity_types"),
                self.identity_lookup,
            )

            in_deg_norm = min(1.0, float(graph.in_degree(nid)) / float(max_deg))
            out_deg_norm = min(1.0, float(graph.out_degree(nid)) / float(max_deg))
            actor_ids = data.get("actor_ids") or []
            device_ids = data.get("device_ids") or []
            actor_count_norm = min(1.0, float(len(actor_ids)) / 10.0)
            device_count_norm = min(1.0, float(len(device_ids)) / 10.0)

            struct_vec = np.array(
                [in_deg_norm, out_deg_norm, actor_count_norm, device_count_norm],
                dtype=np.float32,
            )
            rows.append(
                np.concatenate([subtype_vec, integrity_vec, perm_vec, identity_vec, struct_vec])
            )

        out = np.vstack(rows).astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError("Non-finite value generated in node features.")
        return out

    def encode_edge_features(
        self,
        edge_records: List[Dict[str, Any]],
        reference_start_time: Optional[datetime] = None,
    ) -> np.ndarray:
        """
        Produces a float32 matrix [len(edge_records), edge_feat_dim] for one relation triplet.
        Note: `is_suspicious` and `risk_score` are strictly excluded from edge features.
        """
        feat_dim = len(self.edge_feature_names)
        if not edge_records:
            return np.zeros((0, feat_dim), dtype=np.float32)

        rows: List[np.ndarray] = []
        for rec in edge_records:
            cat_vec = _one_hot(rec.get("event_category", UNK_TOKEN), self.category_lookup)
            rel_vec = _one_hot(rec.get("relation", UNK_TOKEN), self.relation_lookup)
            int_vec = _one_hot(rec.get("integrity_level", UNK_TOKEN), self.integrity_lookup)
            perm_vec = _one_hot(rec.get("permissions", UNK_TOKEN), self.permission_lookup)
            id_vec = _one_hot(rec.get("identity_type", UNK_TOKEN), self.identity_lookup)

            payload = self._safe_payload_bytes(rec)
            log_payload_norm = min(1.0, math.log1p(payload) / self.max_log_payload)

            dt = _parse_timestamp(str(rec.get("timestamp", "")))
            if dt is not None:
                hour_frac = (dt.hour * 3600 + dt.minute * 60 + dt.second) / 86400.0
                hour_sin = math.sin(2.0 * math.pi * hour_frac)
                hour_cos = math.cos(2.0 * math.pi * hour_frac)
                if reference_start_time is not None:
                    elapsed_hrs = max(0.0, (dt - reference_start_time).total_seconds() / 3600.0)
                else:
                    elapsed_hrs = 0.0
            else:
                hour_sin, hour_cos, elapsed_hrs = 0.0, 1.0, 0.0

            num_time_vec = np.array(
                [log_payload_norm, hour_sin, hour_cos, min(24.0, elapsed_hrs) / 24.0],
                dtype=np.float32,
            )
            rows.append(
                np.concatenate([cat_vec, rel_vec, int_vec, perm_vec, id_vec, num_time_vec])
            )

        out = np.vstack(rows).astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError("Non-finite value generated in edge features.")
        return out

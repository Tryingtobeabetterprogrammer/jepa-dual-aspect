"""
Cybersecurity Behavior Event Simulator for Industry 5.0 / Zero Trust Architecture (Phase 2).
Generates synthetic, reproducible events across all 7 behavioral categories,
using the 8 canonical entity types and 12 relations from schema.py,
with structured synthetic attribution and per-event permission/integrity metadata.
"""

import argparse
import os
import random
import sys
from datetime import datetime, timedelta
import pandas as pd

# Allow running directly as a script or as an imported module
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.graph_ingestion.config import Phase2Config
from src.graph_ingestion.schema import (
    add_synthetic_collaboration_events,
    normalize_entity_type,
    validate_events_dataframe,
)


class CyberBehaviorSimulator:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.base_time = datetime(2026, 11, 24, 9, 0, 0)

    def _build_templates(self):
        # -------------------------------------------------------------
        # 1. NORMAL BEHAVIOR TEMPLATES (Industry 5.0 & Enterprise CPS)
        # -------------------------------------------------------------
        normal_templates = [
            # Process creation
            {
                "event_category": "process_creation",
                "source_id": "proc:explorer.exe:1024",
                "source_subtype": "Process",
                "target_id": "proc:scada_client.exe:3412",
                "target_subtype": "Process",
                "relation": "SPAWNS",
                "action": "create_child_process",
                "integrity_level": "Medium",
                "permissions": "Execute",
                "is_suspicious": 0,
                "risk_score": 0.05,
                "details": "Operator launches SCADA client UI",
                "actor_id": "actor:op_alice",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 3412,
                "parent_process_id": 1024,
                "identity_type": "Human",
            },
            {
                "event_category": "process_creation",
                "source_id": "proc:services.exe:650",
                "source_subtype": "Process",
                "target_id": "proc:telemetry_agent.exe:2104",
                "target_subtype": "Process",
                "relation": "SPAWNS",
                "action": "start_service",
                "integrity_level": "System",
                "permissions": "FullControl",
                "is_suspicious": 0,
                "risk_score": 0.02,
                "details": "Service controller starts telemetry monitoring agent",
                "actor_id": "actor:svc_telemetry",
                "user_id": "user:SYSTEM_sim",
                "device_id": "dev:scada_srv_01",
                "process_id": 2104,
                "parent_process_id": 650,
                "identity_type": "Machine",
            },
            # File access
            {
                "event_category": "file_access",
                "source_id": "proc:scada_client.exe:3412",
                "source_subtype": "Process",
                "target_id": "file:C:\\CPS\\Configs\\controller_limits.json",
                "target_subtype": "File",
                "relation": "READS_FILE",
                "action": "read_configuration",
                "integrity_level": "Medium",
                "permissions": "Read",
                "is_suspicious": 0,
                "risk_score": 0.01,
                "details": "Normal config read for operational bounds",
                "actor_id": "actor:op_alice",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 3412,
                "parent_process_id": 1024,
                "identity_type": "Human",
            },
            {
                "event_category": "file_access",
                "source_id": "proc:telemetry_agent.exe:2104",
                "source_subtype": "Process",
                "target_id": "file:C:\\Logs\\telemetry_20261124.log",
                "target_subtype": "File",
                "relation": "WRITES_FILE",
                "action": "append_log_entry",
                "integrity_level": "System",
                "permissions": "Write",
                "is_suspicious": 0,
                "risk_score": 0.01,
                "details": "Telemetry agent appends sensor readings",
                "actor_id": "actor:svc_telemetry",
                "user_id": "user:SYSTEM_sim",
                "device_id": "dev:scada_srv_01",
                "process_id": 2104,
                "parent_process_id": 650,
                "identity_type": "Machine",
            },
            # Network connections (subtype NetworkEndpoint -> canonical Network)
            {
                "event_category": "network_connection",
                "source_id": "proc:telemetry_agent.exe:2104",
                "source_subtype": "Process",
                "target_id": "net:10.10.4.50:502",
                "target_subtype": "NetworkEndpoint",
                "relation": "CONNECTS_TO",
                "action": "modbus_tcp_poll",
                "integrity_level": "System",
                "permissions": "NetworkAccess",
                "is_suspicious": 0,
                "risk_score": 0.04,
                "details": "Routine Modbus poll to PLC 10.10.4.50",
                "actor_id": "actor:svc_telemetry",
                "user_id": "user:SYSTEM_sim",
                "device_id": "dev:scada_srv_01",
                "process_id": 2104,
                "parent_process_id": 650,
                "identity_type": "Machine",
            },
            {
                "event_category": "network_connection",
                "source_id": "proc:scada_client.exe:3412",
                "source_subtype": "Process",
                "target_id": "net:10.10.2.10:443",
                "target_subtype": "NetworkEndpoint",
                "relation": "CONNECTS_TO",
                "action": "https_telemetry_sync",
                "integrity_level": "Medium",
                "permissions": "NetworkAccess",
                "is_suspicious": 0,
                "risk_score": 0.03,
                "details": "Encrypted dashboard sync to central historian",
                "actor_id": "actor:cobot_assist_01",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 3412,
                "parent_process_id": 1024,
                "identity_type": "Hybrid",
            },
            # Registry operations (subtype RegistryKey -> canonical Registry)
            {
                "event_category": "registry_operation",
                "source_id": "proc:scada_client.exe:3412",
                "source_subtype": "Process",
                "target_id": "reg:HKLM\\Software\\IndustryCPS\\TelemetryRate",
                "target_subtype": "RegistryKey",
                "relation": "QUERIES_REGISTRY",
                "action": "read_registry_value",
                "integrity_level": "Medium",
                "permissions": "Read",
                "is_suspicious": 0,
                "risk_score": 0.01,
                "details": "Reads poll interval preference",
                "actor_id": "actor:op_alice",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 3412,
                "parent_process_id": 1024,
                "identity_type": "Human",
            },
            # Memory activity (subtype MemoryRegion -> canonical Memory)
            {
                "event_category": "memory_activity",
                "source_id": "proc:scada_client.exe:3412",
                "source_subtype": "Process",
                "target_id": "mem:heap:scada_client:3412",
                "target_subtype": "MemoryRegion",
                "relation": "ALLOCATES_MEMORY",
                "action": "virtual_alloc_commit",
                "integrity_level": "Medium",
                "permissions": "ReadWrite",
                "is_suspicious": 0,
                "risk_score": 0.02,
                "details": "Normal heap allocation for telemetry buffer",
                "actor_id": "actor:op_alice",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 3412,
                "parent_process_id": 1024,
                "identity_type": "Human",
            },
            # Mutex operations
            {
                "event_category": "mutex_operation",
                "source_id": "proc:scada_client.exe:3412",
                "source_subtype": "Process",
                "target_id": "mutex:Global\\SingleInstance_ScadaClient",
                "target_subtype": "Mutex",
                "relation": "CREATES_MUTEX",
                "action": "create_named_mutex",
                "integrity_level": "Medium",
                "permissions": "Synchronize",
                "is_suspicious": 0,
                "risk_score": 0.01,
                "details": "Enforces single client instance execution",
                "actor_id": "actor:op_alice",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 3412,
                "parent_process_id": 1024,
                "identity_type": "Human",
            },
            # System interactions (subtype SystemAPI -> canonical System)
            {
                "event_category": "system_interaction",
                "source_id": "proc:telemetry_agent.exe:2104",
                "source_subtype": "Process",
                "target_id": "sys:NtQuerySystemInformation",
                "target_subtype": "SystemAPI",
                "relation": "CALLS_API",
                "action": "query_cpu_metrics",
                "integrity_level": "System",
                "permissions": "Execute",
                "is_suspicious": 0,
                "risk_score": 0.02,
                "details": "Queries host performance telemetry",
                "actor_id": "actor:svc_telemetry",
                "user_id": "user:SYSTEM_sim",
                "device_id": "dev:scada_srv_01",
                "process_id": 2104,
                "parent_process_id": 650,
                "identity_type": "Machine",
            },
            # Attribute verification (subtype SecurityAttribute -> canonical Attribute)
            {
                "event_category": "system_interaction",
                "source_id": "proc:scada_client.exe:3412",
                "source_subtype": "Process",
                "target_id": "attr:Role_Operator_Standard",
                "target_subtype": "SecurityAttribute",
                "relation": "CALLS_API",
                "action": "check_token_membership",
                "integrity_level": "Medium",
                "permissions": "Read",
                "is_suspicious": 0,
                "risk_score": 0.01,
                "details": "Verifies operator security attribute token",
                "actor_id": "actor:op_alice",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 3412,
                "parent_process_id": 1024,
                "identity_type": "Human",
            },
        ]

        # -------------------------------------------------------------
        # 2. SUSPICIOUS / MALICIOUS BEHAVIOR TEMPLATES (Zero Trust Violations)
        # -------------------------------------------------------------
        suspicious_templates = [
            # Suspicious Process creation
            {
                "event_category": "process_creation",
                "source_id": "proc:scada_client.exe:3412",
                "source_subtype": "Process",
                "target_id": "proc:powershell.exe:5892",
                "target_subtype": "Process",
                "relation": "SPAWNS",
                "action": "spawn_hidden_powershell",
                "integrity_level": "High",
                "permissions": "Execute",
                "is_suspicious": 1,
                "risk_score": 0.88,
                "details": "Anomalous child shell spawned by industrial UI",
                "actor_id": "actor:cobot_assist_01",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 5892,
                "parent_process_id": 3412,
                "identity_type": "Hybrid",
            },
            # Suspicious Memory activity
            {
                "event_category": "memory_activity",
                "source_id": "proc:powershell.exe:5892",
                "source_subtype": "Process",
                "target_id": "proc:telemetry_agent.exe:2104",
                "target_subtype": "Process",
                "relation": "INJECTS_MEMORY",
                "action": "write_process_memory",
                "integrity_level": "System",
                "permissions": "WriteExecute",
                "is_suspicious": 1,
                "risk_score": 0.95,
                "details": "Unauthorized code injection into trusted system agent",
                "actor_id": "actor:unknown_script",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 5892,
                "parent_process_id": 3412,
                "identity_type": "Machine",
            },
            # Suspicious Registry operation
            {
                "event_category": "registry_operation",
                "source_id": "proc:powershell.exe:5892",
                "source_subtype": "Process",
                "target_id": "reg:HKLM\\Software\\Microsoft\\Windows\\CurrentVersion\\Run\\BackdoorAgent",
                "target_subtype": "RegistryKey",
                "relation": "SETS_REGISTRY",
                "action": "create_run_key",
                "integrity_level": "High",
                "permissions": "Write",
                "is_suspicious": 1,
                "risk_score": 0.92,
                "details": "Unauthorized autorun persistence registered",
                "actor_id": "actor:unknown_script",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 5892,
                "parent_process_id": 3412,
                "identity_type": "Machine",
            },
            # Suspicious File access
            {
                "event_category": "file_access",
                "source_id": "proc:powershell.exe:5892",
                "source_subtype": "Process",
                "target_id": "file:C:\\CPS\\Configs\\safety_interlocks.bin",
                "target_subtype": "File",
                "relation": "WRITES_FILE",
                "action": "overwrite_critical_safety_file",
                "integrity_level": "High",
                "permissions": "WriteDelete",
                "is_suspicious": 1,
                "risk_score": 0.96,
                "details": "Direct tampering of physical safety limits",
                "actor_id": "actor:unknown_script",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 5892,
                "parent_process_id": 3412,
                "identity_type": "Machine",
            },
            # Suspicious Mutex operation
            {
                "event_category": "mutex_operation",
                "source_id": "proc:powershell.exe:5892",
                "source_subtype": "Process",
                "target_id": "mutex:BaseNamedObjects\\Stuxnet_ZeroTrust_Bypass",
                "target_subtype": "Mutex",
                "relation": "CREATES_MUTEX",
                "action": "mutex_lock",
                "integrity_level": "High",
                "permissions": "Synchronize",
                "is_suspicious": 1,
                "risk_score": 0.89,
                "details": "Known malicious mutex signature detected",
                "actor_id": "actor:unknown_script",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 5892,
                "parent_process_id": 3412,
                "identity_type": "Machine",
            },
            # Suspicious Network connection
            {
                "event_category": "network_connection",
                "source_id": "proc:telemetry_agent.exe:2104",
                "source_subtype": "Process",
                "target_id": "net:198.51.100.89:4444",
                "target_subtype": "NetworkEndpoint",
                "relation": "CONNECTS_TO",
                "action": "c2_reverse_shell",
                "integrity_level": "System",
                "permissions": "NetworkAccess",
                "is_suspicious": 1,
                "risk_score": 0.97,
                "details": "Outbound reverse TCP shell beacon to external untrusted IP",
                "actor_id": "actor:svc_telemetry",
                "user_id": "user:SYSTEM_sim",
                "device_id": "dev:scada_srv_01",
                "process_id": 2104,
                "parent_process_id": 650,
                "identity_type": "Machine",
            },
            # Suspicious Attribute / Privilege Escalation (subtype PrivilegeAttribute -> canonical Attribute)
            {
                "event_category": "system_interaction",
                "source_id": "proc:powershell.exe:5892",
                "source_subtype": "Process",
                "target_id": "attr:SeDebugPrivilege",
                "target_subtype": "PrivilegeAttribute",
                "relation": "CALLS_API",
                "action": "adjust_token_privileges",
                "integrity_level": "High",
                "permissions": "FullControl",
                "is_suspicious": 1,
                "risk_score": 0.91,
                "details": "Unauthorized token escalation to SeDebugPrivilege",
                "actor_id": "actor:unknown_script",
                "user_id": "user:alice_sim",
                "device_id": "dev:hmi_ws_01",
                "process_id": 5892,
                "parent_process_id": 3412,
                "identity_type": "Machine",
            },
        ]
        return normal_templates, suspicious_templates

    def generate_events(
        self,
        num_normal: int = 50,
        num_suspicious: int = 15,
        interleave: bool = True,
    ) -> pd.DataFrame:
        """
        Deterministically generates synthetic cybersecurity behavior events using
        an isolated Random(seed) instance so repeated runs with the same seed match exactly.

        Args:
            num_normal: Number of synthetic normal events.
            num_suspicious: Number of synthetic suspicious events.
            interleave: When True (default), normal and suspicious events are shuffled
                along the timeline so classes are not artificially segregated at the start
                vs. end. When False, preserves legacy sequential generation.
        """
        if num_normal < 0 or num_suspicious < 0 or (num_normal + num_suspicious) == 0:
            raise ValueError("num_normal and num_suspicious must be non-negative and sum to > 0.")

        rng = random.Random(self.seed)
        normal_templates, suspicious_templates = self._build_templates()
        events = []
        current_time = self.base_time

        schedule = [0] * num_normal + [1] * num_suspicious
        if interleave:
            rng.shuffle(schedule)

        for is_susp in schedule:
            if is_susp == 0:
                current_time += timedelta(seconds=rng.randint(1, 15))
                tpl = normal_templates[rng.randrange(len(normal_templates))].copy()
                payload = rng.randint(64, 4096)
            else:
                current_time += timedelta(seconds=rng.randint(2, 20))
                tpl = suspicious_templates[rng.randrange(len(suspicious_templates))].copy()
                payload = rng.randint(1024, 65536)

            src_canon, src_sub = normalize_entity_type(tpl["source_subtype"])
            dst_canon, dst_sub = normalize_entity_type(tpl["target_subtype"])
            tpl["source_type"] = src_canon
            tpl["source_subtype"] = src_sub
            tpl["target_type"] = dst_canon
            tpl["target_subtype"] = dst_sub
            tpl["timestamp"] = current_time.strftime("%Y-%m-%d %H:%M:%S")
            tpl["payload_bytes"] = payload
            events.append(tpl)

        df = add_synthetic_collaboration_events(pd.DataFrame(events))
        df = df.sort_values(by="timestamp").reset_index(drop=True)
        validate_events_dataframe(df)
        return df

    @staticmethod
    def save_events(df: pd.DataFrame, output_path: str, overwrite: bool = False) -> str:
        """
        Saves generated events to CSV while preventing silent overwrites unless overwrite=True.
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        if os.path.exists(output_path) and not overwrite:
            raise FileExistsError(
                f"Refusing to silently overwrite existing dataset: {output_path}. "
                f"Pass --overwrite (or overwrite=True) or specify a new --output path."
            )
        df.to_csv(output_path, index=False)
        return output_path


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic Phase 2 cyber behavior events.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--num-normal", type=int, default=50, help="Number of normal events")
    parser.add_argument("--num-suspicious", type=int, default=15, help="Number of suspicious events")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("interleaved", "sequential"),
        default="interleaved",
        help="Event timeline generation mode",
    )
    parser.add_argument("--output", type=str, default=None, help="Optional custom output CSV path")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output CSV")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = Phase2Config(
        seed=args.seed,
        num_normal=args.num_normal,
        num_suspicious=args.num_suspicious,
        generation_mode=args.mode,
        output_csv=args.output,
        overwrite=args.overwrite,
    )
    sim = CyberBehaviorSimulator(seed=cfg.seed)
    df = sim.generate_events(
        num_normal=cfg.num_normal,
        num_suspicious=cfg.num_suspicious,
        interleave=(cfg.generation_mode == "interleaved"),
    )
    out_path = cfg.resolve_csv_path(project_root=_PROJECT_ROOT)
    sim.save_events(df, out_path, overwrite=cfg.overwrite)
    print(f"Generated {len(df)} synthetic cybersecurity behavior events (seed={cfg.seed}, mode={cfg.generation_mode}).")
    print(f"Saved to: {out_path}")
    print("\nCategory counts:")
    print(df["event_category"].value_counts().to_dict())

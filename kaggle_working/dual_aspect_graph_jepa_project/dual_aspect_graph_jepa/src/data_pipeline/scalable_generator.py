"""
Phase 4.6B Scalable Multi-Run Synthetic Cyber Behavior Generator.

Generates diverse, independent simulation runs strictly conforming to the Phase 2
canonical schema (8 entity types, 12 canonical relations, 7 event categories,
22 required columns) while avoiding cross-run entity ID leakage and reducing
trivial deterministic label shortcuts.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
import random
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.data_pipeline.expansion_config import DatasetExpansionConfig
from src.graph_ingestion.schema import (
    add_synthetic_collaboration_events,
    normalize_entity_type,
    validate_events_dataframe,
)

NORMAL_SCENARIO_FAMILIES: Tuple[str, ...] = (
    "hmi_operator_shift",
    "scada_telemetry_poll",
    "historian_backup_sync",
    "cobot_maintenance_diag",
)

SUSPICIOUS_SCENARIO_FAMILIES: Tuple[str, ...] = (
    "lolbin_script_execution",
    "memory_injection_pivot",
    "registry_persistence_tamper",
    "c2_exfiltration_beacon",
)


@dataclass
class SimulationRunRecord:
    """Container for one independent synthetic simulation run."""

    run_id: str
    run_seed: int
    run_index: int
    normal_scenario: str
    suspicious_scenario: str
    num_events: int
    num_normal: int
    num_suspicious: int
    start_time: str
    end_time: str
    events_df: pd.DataFrame


class ScalableBehaviorGenerator:
    """
    Reproducible multi-run generator with run-scoped entity pools, varied timing,
    and reduced label shortcuts.
    """

    def __init__(self, config: DatasetExpansionConfig):
        config.validate()
        self.config = config
        self.anchor_time = datetime(2026, 11, 1, 8, 0, 0)

    @staticmethod
    def _build_run_entity_pool(run_id: str, rng: random.Random) -> Dict[str, Any]:
        """Creates run-scoped entity identifiers so no entity IDs leak across runs."""
        host_tag = f"ws_{run_id}_{rng.randint(10, 99)}"
        srv_tag = f"srv_{run_id}_{rng.randint(10, 99)}"
        pids = rng.sample(range(1100, 9800), 6)

        procs = [
            (f"proc:{run_id}:explorer.exe:{pids[0]}", pids[0], 4),
            (f"proc:{run_id}:scada_client.exe:{pids[1]}", pids[1], pids[0]),
            (f"proc:{run_id}:telemetry_agent.exe:{pids[2]}", pids[2], 650),
            (f"proc:{run_id}:diag_cli.exe:{pids[3]}", pids[3], pids[1]),
            (f"proc:{run_id}:updater_svc.exe:{pids[4]}", pids[4], 650),
            (f"proc:{run_id}:script_host.exe:{pids[5]}", pids[5], pids[1]),
        ]
        files = [
            f"file:{run_id}:C:\\CPS\\Configs\\limits_{rng.randint(1,9)}.json",
            f"file:{run_id}:C:\\Logs\\telemetry_{rng.randint(100,999)}.log",
            f"file:{run_id}:C:\\CPS\\Configs\\interlocks_{rng.randint(1,9)}.bin",
            f"file:{run_id}:C:\\CPS\\Staging\\patch_{rng.randint(10,99)}.dat",
        ]
        networks = [
            f"net:{run_id}:10.10.{rng.randint(1,20)}.{rng.randint(10,90)}:502",
            f"net:{run_id}:10.10.{rng.randint(1,20)}.{rng.randint(100,200)}:443",
            f"net:{run_id}:198.51.100.{rng.randint(10,240)}:{rng.choice([443, 4444, 8443])}",
            f"net:{run_id}:203.0.113.{rng.randint(10,240)}:{rng.choice([8080, 9001])}",
        ]
        registries = [
            f"reg:{run_id}:HKLM\\Software\\IndustryCPS\\PollRate_{rng.randint(1,9)}",
            f"reg:{run_id}:HKLM\\Software\\Microsoft\\Windows\\CurrentVersion\\Run\\Agent_{rng.randint(1,9)}",
            f"reg:{run_id}:HKLM\\System\\CurrentControlSet\\Services\\CPS_{rng.randint(1,9)}",
        ]
        memories = [
            f"mem:{run_id}:heap:scada:{pids[1]}",
            f"mem:{run_id}:shared:telemetry:{pids[2]}",
        ]
        mutexes = [
            f"mutex:{run_id}:Global\\SingleInstance_{rng.randint(100,999)}",
            f"mutex:{run_id}:BaseNamedObjects\\Lock_{rng.randint(100,999)}",
        ]
        attributes = [
            f"attr:{run_id}:Role_Operator_{rng.randint(1,5)}",
            f"attr:{run_id}:Priv_Token_{rng.randint(1,5)}",
        ]
        systems = [
            f"sys:{run_id}:NtQuerySystemInformation",
            f"sys:{run_id}:NtOpenProcessToken",
        ]
        actors = [
            (f"actor:{run_id}:op_human", f"user:{run_id}:operator", f"dev:{host_tag}", "Human"),
            (f"actor:{run_id}:svc_machine", f"user:{run_id}:SYSTEM", f"dev:{srv_tag}", "Machine"),
            (f"actor:{run_id}:cobot_hybrid", f"user:{run_id}:cobot", f"dev:{host_tag}", "Hybrid"),
        ]
        return {
            "procs": procs,
            "files": files,
            "networks": networks,
            "registries": registries,
            "memories": memories,
            "mutexes": mutexes,
            "attributes": attributes,
            "systems": systems,
            "actors": actors,
        }

    @staticmethod
    def _sample_normal_event(
        pool: Dict[str, Any],
        rng: random.Random,
        ts_str: str,
    ) -> Dict[str, Any]:
        procs = pool["procs"]
        actor_id, user_id, device_id, id_type = rng.choice(pool["actors"])
        src_id, pid, ppid = rng.choice(procs[:5])  # benign processes (also overlap with suspicious)
        integrity = rng.choice(["Medium", "High", "System"])
        # Overlapping payload distribution with suspicious events to prevent trivial threshold leakage
        payload = rng.randint(64, 16384)

        choice = rng.randrange(8)
        if choice == 0:
            dst_id, c_pid, c_ppid = rng.choice(procs[1:5])
            cat, src_sub, dst_sub, rel, act, perm = (
                "process_creation", "Process", "Process", "SPAWNS", "start_worker", "Execute"
            )
            pid, ppid = c_pid, c_ppid
            details = "Routine CPS worker process launch"
        elif choice == 1:
            dst_id = rng.choice(pool["files"][:2])
            cat, src_sub, dst_sub, rel, act, perm = (
                "file_access", "Process", "File", "READS_FILE", "read_config", "Read"
            )
            details = "Normal configuration or log read"
        elif choice == 2:
            dst_id = rng.choice(pool["files"][1:4])
            cat, src_sub, dst_sub, rel, act, perm = (
                "file_access", "Process", "File", "WRITES_FILE", "append_log", "Write"
            )
            details = "Routine operational log or staging write"
        elif choice == 3:
            dst_id = rng.choice(pool["networks"][:2])
            cat, src_sub, dst_sub, rel, act, perm = (
                "network_connection", "Process", "NetworkEndpoint", "CONNECTS_TO", "telemetry_poll", "NetworkAccess"
            )
            details = "Routine encrypted poll or historian sync"
        elif choice == 4:
            dst_id = rng.choice(pool["registries"][:2])
            cat, src_sub, dst_sub, rel, act, perm = (
                "registry_operation", "Process", "RegistryKey", "QUERIES_REGISTRY", "query_reg", "Read"
            )
            details = "Reads CPS service configuration key"
        elif choice == 5:
            dst_id = rng.choice(pool["memories"])
            cat, src_sub, dst_sub, rel, act, perm = (
                "memory_activity", "Process", "MemoryRegion", "ALLOCATES_MEMORY", "alloc_buffer", "ReadWrite"
            )
            details = "Normal telemetry buffer allocation"
        elif choice == 6:
            dst_id = rng.choice(pool["mutexes"])
            cat, src_sub, dst_sub, rel, act, perm = (
                "mutex_operation", "Process", "Mutex", "CREATES_MUTEX", "create_mutex", "Synchronize"
            )
            details = "Synchronization mutex acquisition"
        else:
            if rng.random() < 0.5:
                dst_id = rng.choice(pool["systems"])
                dst_sub = "SystemAPI"
                act = "query_system_api"
            else:
                dst_id = rng.choice(pool["attributes"])
                dst_sub = "SecurityAttribute"
                act = "verify_attribute"
            cat, src_sub, rel, perm = "system_interaction", "Process", "CALLS_API", "Execute"
            details = "Routine system or attribute verification"

        src_canon, src_sub_norm = normalize_entity_type(src_sub)
        dst_canon, dst_sub_norm = normalize_entity_type(dst_sub)
        return {
            "timestamp": ts_str,
            "event_category": cat,
            "source_id": src_id,
            "source_type": src_canon,
            "source_subtype": src_sub_norm,
            "target_id": dst_id,
            "target_type": dst_canon,
            "target_subtype": dst_sub_norm,
            "relation": rel,
            "action": act,
            "integrity_level": integrity,
            "permissions": perm,
            "payload_bytes": payload,
            "is_suspicious": 0,
            "risk_score": round(rng.uniform(0.01, 0.12), 4),
            "details": details,
            "actor_id": actor_id,
            "user_id": user_id,
            "device_id": device_id,
            "process_id": pid,
            "parent_process_id": ppid,
            "identity_type": id_type,
        }

    @staticmethod
    def _sample_suspicious_event(
        pool: Dict[str, Any],
        rng: random.Random,
        ts_str: str,
    ) -> Dict[str, Any]:
        procs = pool["procs"]
        actor_id, user_id, device_id, id_type = rng.choice(pool["actors"])
        # Shared processes can also appear as compromised sources
        src_id, pid, ppid = rng.choice(procs[1:])
        integrity = rng.choice(["Medium", "High", "System"])
        payload = rng.randint(256, 32768)

        choice = rng.randrange(7)
        if choice == 0:
            dst_id, c_pid, c_ppid = rng.choice(procs[3:])
            cat, src_sub, dst_sub, rel, act, perm = (
                "process_creation", "Process", "Process", "SPAWNS", "spawn_anomalous_child", "Execute"
            )
            pid, ppid = c_pid, c_ppid
            details = "Unexpected child process execution chain"
        elif choice == 1:
            dst_id, _, _ = rng.choice(procs[1:4])
            cat, src_sub, dst_sub, rel, act, perm = (
                "memory_activity", "Process", "Process", "INJECTS_MEMORY", "remote_mem_write", "WriteExecute"
            )
            details = "Cross-process memory write attempt"
        elif choice == 2:
            dst_id = rng.choice(pool["registries"][1:])
            cat, src_sub, dst_sub, rel, act, perm = (
                "registry_operation", "Process", "RegistryKey", "SETS_REGISTRY", "modify_persistence_key", "Write"
            )
            details = "Unauthorized persistence key modification"
        elif choice == 3:
            dst_id = rng.choice(pool["files"][2:])
            cat, src_sub, dst_sub, rel, act, perm = (
                "file_access", "Process", "File", "WRITES_FILE", "tamper_critical_file", "WriteDelete"
            )
            details = "Critical control configuration modification"
        elif choice == 4:
            dst_id = rng.choice(pool["mutexes"])
            cat, src_sub, dst_sub, rel, act, perm = (
                "mutex_operation", "Process", "Mutex", "CREATES_MUTEX", "anomalous_mutex_lock", "Synchronize"
            )
            details = "Suspicious synchronization lock behavior"
        elif choice == 5:
            dst_id = rng.choice(pool["networks"][2:])
            cat, src_sub, dst_sub, rel, act, perm = (
                "network_connection", "Process", "NetworkEndpoint", "CONNECTS_TO", "outbound_c2_beacon", "NetworkAccess"
            )
            details = "Anomalous outbound session to external endpoint"
        else:
            dst_id = rng.choice(pool["attributes"])
            cat, src_sub, dst_sub, rel, act, perm = (
                "system_interaction", "Process", "PrivilegeAttribute", "CALLS_API", "escalate_token_priv", "FullControl"
            )
            details = "Privilege token escalation attempt"

        src_canon, src_sub_norm = normalize_entity_type(src_sub)
        dst_canon, dst_sub_norm = normalize_entity_type(dst_sub)
        return {
            "timestamp": ts_str,
            "event_category": cat,
            "source_id": src_id,
            "source_type": src_canon,
            "source_subtype": src_sub_norm,
            "target_id": dst_id,
            "target_type": dst_canon,
            "target_subtype": dst_sub_norm,
            "relation": rel,
            "action": act,
            "integrity_level": integrity,
            "permissions": perm,
            "payload_bytes": payload,
            "is_suspicious": 1,
            "risk_score": round(rng.uniform(0.75, 0.99), 4),
            "details": details,
            "actor_id": actor_id,
            "user_id": user_id,
            "device_id": device_id,
            "process_id": pid,
            "parent_process_id": ppid,
            "identity_type": id_type,
        }

    def generate_run(self, run_index: int) -> SimulationRunRecord:
        run_seed = self.config.base_seed + run_index * 101
        run_id = f"run_{run_index:03d}"
        rng = random.Random(run_seed)

        num_events = rng.randint(
            self.config.events_per_run_min, self.config.events_per_run_max
        )
        susp_ratio = rng.uniform(
            self.config.suspicious_ratio_min, self.config.suspicious_ratio_max
        )
        num_suspicious = max(1, int(round(num_events * susp_ratio)))
        num_normal = max(1, num_events - num_suspicious)

        pool = self._build_run_entity_pool(run_id, rng)
        normal_scenario = rng.choice(NORMAL_SCENARIO_FAMILIES)
        suspicious_scenario = rng.choice(SUSPICIOUS_SCENARIO_FAMILIES)

        # Non-overlapping wall-clock day offset per simulation run
        current_time = self.anchor_time + timedelta(days=run_index, minutes=rng.randint(0, 30))

        schedule = [0] * num_normal + [1] * num_suspicious
        rng.shuffle(schedule)

        rows: List[Dict[str, Any]] = []
        for is_susp in schedule:
            current_time += timedelta(seconds=rng.randint(1, 12))
            ts_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
            if is_susp == 0:
                rows.append(self._sample_normal_event(pool, rng, ts_str))
            else:
                rows.append(self._sample_suspicious_event(pool, rng, ts_str))

        df = add_synthetic_collaboration_events(
            pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
        )
        validate_events_dataframe(df)

        return SimulationRunRecord(
            run_id=run_id,
            run_seed=run_seed,
            run_index=run_index,
            normal_scenario=normal_scenario,
            suspicious_scenario=suspicious_scenario,
            num_events=len(df),
            num_normal=num_normal + 2,
            num_suspicious=num_suspicious,
            start_time=str(df["timestamp"].iloc[0]),
            end_time=str(df["timestamp"].iloc[-1]),
            events_df=df,
        )

    def generate_all_runs(self) -> List[SimulationRunRecord]:
        return [self.generate_run(i) for i in range(self.config.num_runs)]

# Phase 4.6B — Dataset Expansion, Diversity & Research Readiness Audit

**Project:** Dual-Aspect Graph-JEPA — Privacy-preserving, resilience-oriented Zero Trust control plane for Industry 5.0 cyber-physical systems.

**Phase status:** Complete

---

## 1. Audit of Existing Simulator (`src/graph_ingestion/simulator.py`)

- **Repeated Static Templates**: `CyberBehaviorSimulator` uses 11 normal and 7 suspicious static templates with hardcoded entity IDs, yielding only ~19 unique nodes regardless of event count.
- **Label Shortcut Risks**: Hardcoded entity IDs (`proc:powershell.exe:5892`, `actor:unknown_script`), disjoint payload ranges, and fixed integrity levels create trivial label shortcuts if reused across splits.
- **Timeline Collisions**: Every run starts at `2026-11-24 09:00:00`, risking temporal overlap across independent runs.

## 2. Scalable Generation & Split Design (`src/data_pipeline/`)

- [`expansion_config.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/data_pipeline/expansion_config.py): Preset scales (`small`, `medium`, `large`) and strict parameter validation.
- [`scalable_generator.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/data_pipeline/scalable_generator.py): Generates independent `SimulationRunRecord`s with unique per-run seeds (`base_seed + run_index * 101`), run-scoped entity pools (zero cross-run entity overlap), non-overlapping run timelines (`anchor_time + timedelta(days=run_index)`), overlapping payload/integrity/identity distributions, and strict adherence to the Phase 2 schema (8 entity types, 12 relations, 7 event categories). The two added collaboration relations are project assumptions because the synopsis does not name them.
- [`split_manager.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/data_pipeline/split_manager.py): Assigns entire independent simulation runs to `train`, `val`, and `test`, converts each run into chronological `window_seconds=180` temporal windows, and writes `manifest.json` + per-split CSVs.
- [`dataset_auditor.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/src/data_pipeline/dataset_auditor.py): Audits event/node/edge counts, label ratios, duplicates, sparse/empty windows, entity/run/temporal overlap across splits, schema validity, and non-finite values, writing `audit_report.json` and `audit_summary.md`.
- [`scripts/generate_expanded_dataset.py`](file:///C:/vs_nigga/Dual-Aspect-Graph-JEPA/scripts/generate_expanded_dataset.py): Reproducible CLI generator.

## 3. Data Quality & Research Limitations

> [!WARNING]
> **Synthetic Data Disclaimer:** This expanded dataset is generated purely by a synthetic rule-based simulator. It does **not** represent real-world production cybersecurity telemetry.

- **Template Dependence & Attack Simplification**: Even with run-scoped entity pools and randomized scenario selection, behavior patterns are drawn from a finite set of synthetic CPS templates and cannot capture zero-day or multi-stage APT dynamics.
- **Residual Label Shortcut Risk**: While payload sizes, integrity levels, and shared process names now overlap between normal and suspicious events, certain actions (`outbound_c2_beacon`, `remote_mem_write`) remain correlated with `is_suspicious=1`. For self-supervised Graph-JEPA pretraining, labels are strictly excluded from model inputs.
- **Distribution Shift & External Validity**: Public or real-world ICS/CPS telemetry (e.g., DARPA TC, CIC-IDS, SWaT/WADI, or host EDR logs) will be required for external validity claims. The expanded synthetic dataset is suitable for **initial self-supervised pretraining, pipeline stress-testing, and software/GPU validation**.

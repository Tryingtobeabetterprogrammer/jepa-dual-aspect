# Project audit

Audit basis: original `synopsis_with_equations.docx`, source, tests, generated datasets, local outputs, and the archived Kaggle transfer files. No Kaggle browser execution was available during preparation.

## Implemented and verified locally

- Eight canonical node types and the graph conversion pipeline. The feature encoder emits 39 node features; its current 12-relation schema emits 45 edge features.
- Synthetic run generation, train/validation/test run splits, dataset auditor, temporal features, and leakage-safe context/target sampling.
- HGT context/target encoders, frozen EMA target, type-aware latent aggregation, predictor, masked Smooth L1 JEPA loss, optimizer, validation, checkpointing, and CPU training.
- Att-LPA project variant and finite RO-TDM checker.
- Threat and identity probe heads; limited DP count-release helper; Groth16 demo circuit/prover/verifier.
- Prior recorded verification: 127 unit tests passed, 2 CUDA-only tests skipped; compile check and a medium CPU training run passed. The new deliverable checks are recorded separately in `KAGGLE_READINESS_REPORT.md`.

## Implemented but not independently validated against the synopsis

- The relation-attention Att-LPA code is a project variant; exact paper algorithm and hyperparameters were not reproduced independently.
- Identity assurance uses majority-observed node identity labels and a small synthetic probe, not continuous deployed assurance.
- DP utility is only for bounded synthetic event-category count releases; it does not cover model training/raw telemetry.
- ZKP is a Groth16 research demo with one-party local setup; no Nova or production trusted setup.

## Partial

- Five-state RO-TDM has a finite-input invariant checker, not theorem-prover verification.
- Threat detection and H/M/HM heads run as exploratory downstream probes; current identity result is weak.
- Research benchmarks, calibration, repeated seeds, edge timing, and external data validation are incomplete.

## Not implemented / not evidenced

- Synopsis benchmark claims (>95% threat detection, 73.2% breach exposure reduction, sub-50 ms edge decisions, label-efficiency parity).
- Nova proofs, production key ceremony, theorem-prover verification, edge deployment, ACT-KingKong/CMU/SCADA adapters, real telemetry, fatigue/cognitive features, and external-domain benchmarks.

## Conflicts and compatibility

- Original archived Kaggle source represents 10 relations and 43 edge features. Current local expanded-v12 source has 12 relations and 45 edge features; `SUPERVISES` and `DELEGATES_TO` are explicit project assumptions, not synopsis-defined relation names.
- Both use 8 node types, 39 node features, and HGT/J EPA foundations, but relation metadata affects HGT weights. The old checkpoint cannot be assumed compatible.
- Local current checkpoints for epochs 1-10 exist, including 5 and 6, but the old payload has no `model_metadata`; the archived Kaggle transfer has no checkpoint/notebook. The notebook preserves candidates and skips unverifiable legacy checkpoints.
- New local checkpoints now include schema and architecture metadata. No old checkpoint was changed.

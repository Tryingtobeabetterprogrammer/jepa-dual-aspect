# Dual-Aspect Graph-JEPA

Research prototype for self-supervised learning on synthetic heterogeneous cyber-behavior graphs, with early identity, threat, privacy, and resilience components.

## Synopsis status

**The project is not yet complete against the full synopsis.** The graph pipeline, JEPA pretraining path, and a small downstream evaluation path run locally. Several headline research deliverables remain partial or unimplemented; the current smoke-test metrics do not validate the synopsis claims.

| Synopsis objective | Current state |
|---|---|
| Eight-type heterogeneous behavior graph | Implemented for Process, File, Network, Registry, Memory, Mutex, Attribute, and System. |
| Twelve typed relations | Implemented with ten original relations plus the explicitly documented assumptions `SUPERVISES` and `DELEGATES_TO` for human/AI collaboration. |
| Synthetic data, independent splits, audits | Implemented, including small, medium, and large dataset presets and run-level split auditing. Data is synthetic. |
| HGT context/target encoders and JEPA latent prediction | Implemented, including Smooth L1 objective, stop-gradient target branch, EMA updates, and CPU/CUDA device selection. |
| Att-LPA attention-guided partitioning | Implemented as a relation-attention weighted label propagation strategy, with deterministic quotas and leakage validation. Its semantics are documented as this project's implementation variant. |
| Behavioral threat head | Prototype implemented and fit on frozen per-node JEPA latents using separated suspicious-node labels. |
| H/M/HM identity assurance head | Prototype implemented and fit in the CLI using each node's majority observed identity class. This is not a deployed continuous identity-verification engine. |
| Differential privacy audit logging | A Laplace vector release for synthetic event-category counts with add/remove-one-event L1 sensitivity and epsilon accounting is implemented. It does not privatize model training or arbitrary raw logs. |
| Groth16 zero-knowledge attestation | A Circom/SnarkJS Groth16 demonstration circuit, prover, and verifier are implemented for a private identity-class/risk-threshold claim. The local setup is demo-only; Nova is not implemented. The proof JSON is 721 bytes in the latest recorded run; the synopsis' 192-byte target is not established. |
| Five-state RO-TDM policy | Deterministic policy implemented for Nominal, Elevated, Degraded, Island, and Lockdown. An exhaustive finite-state invariant checker is included; theorem-prover verification and edge deployment are not included. |
| Research claims and benchmark targets | Not established. The repository does not demonstrate >95% attack detection, a 73.2% breach-exposure reduction, sub-50 ms edge decisions, or label-efficiency parity. |

## Implemented pipeline

- Phase 2 schema and simulator create typed event graphs.
- Phase 3 conversion produces PyTorch Geometric `HeteroData`, with labels kept out of model input features.
- Phase 4 sampling makes context and target views and checks for leakage.
- The HGT encoder and JEPA predictor train on context/target patches with a frozen EMA target branch.
- Training supports reproducible seeds, validation, checkpointing, and metric logs.
- The training CLI fits per-node threat and H/M/HM identity probes on frozen JEPA node embeddings. Explicit identity one-hot features are masked for downstream identity training.
- Governance utilities provide a five-state trust policy, a private event-category count release, a Groth16 prototype, and H/M/HM assurance scoring.

The synopsis does not name relation types 11 and 12. This implementation adds
`SUPERVISES` and `DELEGATES_TO` as documented assumptions to cover human/AI
collaboration; confirm those names with the project's author before treating
the schema as a final domain standard.

## Run locally

The project was run with the existing `.venv_phase4` environment on CPU. To repeat the medium-scale end-to-end run:

```powershell
.\.venv_phase4\Scripts\python.exe scripts\train_jepa.py --scale medium --epochs 10 --samples-per-epoch 8 --head-epochs 100 --device cpu --output-dir outputs\jepa_medium_node
```

The CLI loads run CSVs from `data/expanded_v12/<scale>/{train,val,test}`, pretrains JEPA, trains downstream probes, and writes artifacts under the selected output directory. Use `--device auto` to select CUDA when it is available. For Kaggle, the expanded dataset must be present at the selected `--data-dir` path.

Generate and audit a dataset with (the two added collaboration relations are emitted in new runs):

```powershell
.\.venv_phase4\Scripts\python.exe scripts\generate_expanded_dataset.py --scale small --output-dir data/expanded_v12
```

The regenerated `data/expanded_v12` splits contain:

| Scale | Events | Temporal windows | Split audit |
|---|---:|---:|---|
| small | 595 | 26 | leakage checks passed |
| medium | 3,117 | 117 | leakage checks passed |
| large | 9,801 | 366 | leakage checks passed |

Export a differentially private category-count audit:

```powershell
.\.venv_phase4\Scripts\python.exe scripts\export_private_audit.py data\expanded_v12\small\train\run_001.csv --epsilon 1.0 --epsilon-budget 4.0
```

Build and run the Groth16 demonstration (Node.js and npm required):

```powershell
cd privacy_zkp
npm install
npm run build
npm run demo
```

The first demo run generates a small local proving setup. This is **not a trusted production ceremony**. Use a publicly verifiable multi-party setup before any security-sensitive use. The demo uses Groth16 only, not Nova.

Check the finite RO-TDM state classes:

```powershell
.\.venv_phase4\Scripts\python.exe scripts\verify_ro_tdm.py
```

Run the test suite with:

```powershell
.\.venv_phase4\Scripts\python.exe -m unittest discover -s tests -v
```

## Recorded medium-scale run result

Run: `outputs/jepa_medium_node`, medium synthetic dataset, CPU, 10 JEPA epochs, 8 sampled patches per epoch, 100 downstream probe epochs. The run split had 9 training runs, 3 validation runs, and 3 test runs; held-out node probes scored 75 test nodes.

| Measurement | Result |
|---|---:|
| Training / validation / test runs | 9 / 3 / 3 |
| JEPA final train loss | 0.030294 |
| JEPA final validation loss | 0.036275 |
| Valid / skipped JEPA samples in each epoch | 8 / 0 |
| Threat node accuracy / macro F1 | 0.9333 / 0.9316 |
| Identity node accuracy / macro F1 | 0.3467 / 0.3207 |
| Mean identity assurance score | 0.0946 |

These are exploratory results on a small synthetic test split. The threat score is promising as a software check but does not establish external validity; identity prediction generalization is poor in this run. More independent simulation runs, repeated seeds, calibration, and real datasets are required before interpreting the scores as research findings.

Artifacts from that run:

- `outputs/jepa_medium_node/checkpoints/checkpoint_epoch_0010.pt`
- `outputs/jepa_medium_node/logs/training_metrics.jsonl`
- `outputs/jepa_medium_node/governance_heads.pt`
- `outputs/jepa_medium_node/downstream_metrics.json`
- `outputs/private_audit_demo.json`
- `outputs/ro_tdm_verification.json`
- `privacy_zkp/build/demo_result.json`

## Verification performed

- Full suite: **127 tests passed; 2 CUDA-only tests skipped** because this machine has no CUDA GPU.
- Python compilation check: `python -m compileall -q src scripts tests` passed. The invalid `cimport` in the legacy `src/graph_ingestion/test_graph.py` stub was corrected to a normal Python import.
- End-to-end medium CPU training completed and wrote the checkpoint, metrics, and downstream head weights listed above.
- Att-LPA path passes a deterministic, leakage-safe partition test.
- RO-TDM bounded checker explored 3,240 input cases; all listed invariants passed.
- Groth16 circuit compiled and a local demonstration verified an allowed witness and denied a high-risk witness (as `approved=0`). The circuit has a one-party local setup and must not be used in production.
- The package audit reports known vulnerabilities in the local JavaScript development toolchain; `npm audit fix` did not resolve them without a breaking dependency downgrade. `npm audit --omit=dev` reported 0 production dependency vulnerabilities. Treat this circuit toolchain as a research demo and review/update development dependencies before broader use.

## Remaining synopsis work

- Nova proof support, a public multi-party trusted setup, and proof-size/latency work against the synopsis targets.
- The exact Att-LPA paper algorithm and hyperparameters have not been independently reproduced; the implemented version is a transparent project variant.
- The two added relation names are assumptions because the synopsis only specifies a count of 12 relations.
- Theorem-prover verification; the current RO-TDM checker explores finite input classes only.
- Edge hardware testing and end-to-end access-decision latency measurements.
- ACT-KingKong, CMU insider-threat, real SCADA/OT adapters, cognitive/fatigue features, and external-domain benchmarks.
- Repeated-seed experiments and sufficiently large held-out datasets to support the synopsis' accuracy, breach-reduction, and label-efficiency claims. The current identity probe is weak (34.7% accuracy on 75 synthetic nodes).

## Kaggle transfer status

The previous transfer archives are preserved under `kaggle_transfer/`. A new upload-ready notebook and self-contained bundle are provided as `Dual_Aspect_Graph_JEPA_Kaggle.ipynb` and `dual_aspect_graph_jepa_kaggle_bundle.zip`; see `KAGGLE_UPLOAD_INSTRUCTIONS.md`. The notebook's code cells were smoke-run locally on the small synthetic split (one JEPA epoch, CPU), including downstream metrics, artifact export, the DP audit, and RO-TDM checker. Kaggle execution/GPU results have not been verified. The archived Kaggle implementation remains a 10-relation/43-edge-feature schema; the current project uses 12 relations/45 edge features, so old checkpoints are not presumed compatible.

## Google Colab

For an upload-and-run Colab setup, use `Dual_Aspect_Graph_JEPA_Colab.ipynb` with `dual_aspect_graph_jepa_colab_bundle.zip`. The notebook prompts for the ZIP, trains/evaluates, then downloads a results ZIP. Follow `COLAB_UPLOAD_INSTRUCTIONS.md`; Colab/GPU execution has not been verified on Google's hosted runtime.

## Research and deployment limitations

- All checked-in expanded datasets are generated by a synthetic rule-based simulator, not production cybersecurity telemetry.
- The smoke run is not a research benchmark; no repeated seeds, statistically meaningful test split, or external dataset evaluation has been completed.
- The ZK proof system, formal RO-TDM verification, a trained production identity policy, and edge hardware latency tests remain outstanding.
- Do not interpret the prototype scores as a security decision or the scalar DP helper as a guarantee for raw telemetry, model training, or arbitrary logs.

See [`docs/prototype_scope.md`](docs/prototype_scope.md) and the phase notes under [`docs/`](docs/) for implementation details.

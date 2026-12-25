# Dual-Aspect Graph-JEPA: Project Completion Evidence Report

**Prepared:** 28 November 2026  
**Audit scope:** Root repository source, tests, project synopsis, dataset manifests/audits, local outputs, model checkpoints, and available Colab/Kaggle working result folders.

## Executive summary

The repository contains a substantial, executable research prototype. The heterogeneous graph pipeline, synthetic generator and split audits, HGT/JEPA model, Att-LPA variant, training engine, governance prototypes and RO-TDM policy are represented in source and covered to varying degrees by tests and recorded runs. A fresh test run passed 127 tests; 2 CUDA-only tests were skipped because the environment has no CUDA GPU. A recorded 10-epoch CPU training run completed on a medium synthetic dataset and produced held-out node-probe metrics and checkpoints.

Using the explicit synopsis-weighted rubric in `COMPLETION_SCORING.md`, the defensible **core software implementation score is 76.5%**. The separate **experimental validation score is 50%**, and **deployment/security validation is 40%**. These percentages have different denominators and must not be averaged or presented as one research-completion measure. The scores do not substantiate the synopsis' headline benchmark claims.

## Original project objectives

The synopsis' primary objective is an empirically validated, privacy-preserving and resilient Industry 5.0 Zero Trust control plane combining heterogeneous-graph JEPA, continuous H/M/HM identity assurance, behavioral threat scoring, privacy-preserving authorization, and resilient offline governance. Its five specific objectives are:

1. Build an eight-entity, twelve-relation heterogeneous behavior graph.
2. Implement HGT + Att-LPA context/target graph JEPA with Smooth L1 and EMA target updates.
3. Provide identity assurance and threat scoring heads.
4. Integrate Groth16/Nova attestation and differential privacy audit logging.
5. Formalize RO-TDM and validate fail-safe behavior plus edge deployment and latency.

It further claims real ACT-KingKong and SCADA/OT evaluation, >95% threat detection, 73.2% breach-exposure reduction, sub-50 ms decisions, and label-efficiency parity. See `SYNOPSIS_EVIDENCE_MATRIX.md` for the objective-by-objective traceability matrix.

## Objective-wise status and evidence

| Area | Status | Evidence | Main limitation |
|---|---|---|---|
| Eight node types / twelve typed relations | Implemented and verified | Schema/converter source and phase 2/3 tests | Two relation names are project assumptions, not specified by name in synopsis. |
| Data generation/splitting/features | Implemented and verified | Generator, split manager, auditors, `data/expanded_v12` manifests and tests | Data is entirely synthetic. |
| HGT and context/target encoders | Implemented and verified | Model source and encoder/EMA tests | No broad GPU experiment validated in this audit. |
| JEPA predictor/objective and training | Implemented and verified | Predictor/loss/trainer source, tests, 10-epoch root training log and checkpoint inventory | Single small synthetic experiment; not a benchmark. |
| Att-LPA | Partially implemented | `src/sampling/att_lpa.py`, partitioning and leakage tests | Transparent project variant; exact cited algorithm not independently reproduced. |
| Behavioral threat scoring | Demonstration/prototype only | `outputs/jepa_medium_node/downstream_metrics.json` | 93.33% accuracy and 0.932 macro F1 on 75 synthetic test nodes; does not support >95% synopsis claim or external generalization. |
| H/M/HM identity assurance | Demonstration/prototype only | Same downstream metrics artifact | 34.67% accuracy, 0.321 macro F1, mean assurance 0.0946; no continuous deployed policy. |
| DP audit release | Demonstration/prototype only | `outputs/private_audit_demo.json`; governance tests | Synthetic category counts only; not training privacy or general raw-log privacy. |
| Groth16 | Demonstration/prototype only | Circom and SnarkJS source; prior report documents demo behavior | Not rerun during this audit; one-party local setup; proof-size target unproven. |
| Nova | Not implemented | No implementation or proof artifact found | Outstanding. |
| RO-TDM policy | Implemented and verified within bounded scope | Fresh `EVIDENCE/ro_tdm_verification_fresh.json` | 3,240 enumerated finite cases; not a theorem-prover proof. |
| Formal verification | Partially implemented | Finite-state checker only | No theorem-prover/model-checker proof of the system. |
| Edge deployment/latency | Not implemented/evidenced | No device artifacts | No ≤50 ms measurement. |
| Real data and benchmark claims | Not implemented/evidenced | No ACT-KingKong or real SCADA/OT evaluation artifact | No repeated-seed baseline, label-efficiency, breach reduction or external benchmark. |

## Test results

Fresh execution on 28 November 2026 from the repository root:

- Exact command: `.\.venv_phase4\Scripts\python.exe -m unittest discover -s tests -v`.
- Environment: Python 3.11.9; PyTorch 2.15.0+cpu; PyTorch Geometric 2.8.1; CUDA unavailable.
- Result: 127 tests total, 125 passed, 0 failed, 2 skipped.
- Skip reason: both CUDA-only training tests report `CUDA GPU unavailable locally`.
- Raw output: `EVIDENCE/fresh_unittest_output.txt`.
- Results are freshly executed, not copied from historical README claims.

## Training and evaluation evidence

The root local run under `outputs/jepa_medium_node/` records CPU JEPA training for 10 epochs, 8 train patches per epoch and 3 validation patches per epoch. The final train loss is 0.030294 and validation loss is 0.036275. The split comprises 9 train, 3 validation and 3 test runs. The synthetic medium dataset audit reports 3,117 events, 117 windows, no run/entity/temporal split overlap and zero duplicate rows.

Held-out node-probe metrics cover 75 test nodes: threat accuracy 0.9333 and macro F1 0.9316; identity accuracy 0.3467 and macro F1 0.3207. The scores are exploratory and have small, synthetic support. The identity probe is weak. No conclusion about real cybersecurity performance follows.

`EVIDENCE/checkpoint_inventory.md` and `.json` enumerate 51 `.pt` files discovered in root output and Colab/Kaggle result trees. All 51 loaded successfully with `torch.load` in the local environment. Checkpoint copies in the platform-working folders are labeled as copies/results; the audit cannot independently establish hosted platform provenance. No checkpoint was modified. Optimizer state and model metadata availability varies by checkpoint; consult the JSON inventory.

## Privacy, governance and security evidence

- DP artifact reports epsilon 1.0 for one independent Laplace count release with stated L1 sensitivity 1 over synthetic event categories. This is a narrow mechanism demonstration, not a regulatory compliance or whole-training privacy claim.
- RO-TDM fresh checker passed 3,240 enumerated cases, including 1,620 PDP-outage cases; it checks finite policy input classes and explicitly disclaims theorem-prover/deployment proof.
- Groth16 implementation is demo scope. The available source and README describe a local one-party setup. This audit did not rerun npm/circuit setup or proof generation; do not claim the 192-byte target or production soundness ceremony as achieved.
- No Nova, edge hardware, formal theorem proof or independent security review was evidenced.

## Completion scoring

The reproducible arithmetic, weights, rubrics and per-objective basis are in `COMPLETION_SCORING.md`:

- Core software implementation: **76.5%** (weighted rubric, denominator 100).
- Experimental validation: **50%** (denominator 100; synthetic run/audit/tests present, external data/baselines/repeated-seed claims absent).
- Deployment/security validation: **40%** (denominator 100; narrow DP/Groth16 demonstrations and bounded RO-TDM evidence, no formal proof or edge validation).

Implementation completion measures whether the software components exist and run. Experimental validation measures whether research claims have been compared, generalized and statistically supported. Deployment/security validation measures evidence for privacy/proof/security properties and edge behavior. Passing unit tests supports software behavior; it cannot substitute for research benchmarks or security proofs.

## Outstanding work and missing artifacts

1. Add ACT-KingKong and real SCADA/OT data ingestion, permissioned evaluation protocol and dataset documentation.
2. Reproduce the exact Att-LPA method and document relation semantics from the synopsis.
3. Run multiple independent seeds, stronger run-level/sample sizes, confidence intervals, supervised and self-supervised baselines, and label-efficiency experiments.
4. Improve and calibrate the identity assurance system; evaluate identity breach exposure against a defined baseline.
5. Implement Nova if still required; rerun Groth16 in a documented reproducible environment, use a public multi-party setup, measure proof size/latency, and assess circuit/security assumptions.
6. Produce formal RO-TDM verification and test on target edge hardware with end-to-end latency profiling.
7. Add fatigue/cognitive context and multi-timescale JEPA only if still in scope.
8. Create presentation screenshots/diagrams from actual app or notebook runs; none were available in this text-only audit.

## Reproduction

From a PowerShell prompt in the repository root:

```powershell
.\.venv_phase4\Scripts\python.exe -m unittest discover -s tests -v
.\.venv_phase4\Scripts\python.exe scripts\train_jepa.py --scale medium --epochs 10 --samples-per-epoch 8 --head-epochs 100 --device cpu --output-dir outputs\jepa_medium_node
.\.venv_phase4\Scripts\python.exe scripts\verify_ro_tdm.py --output EVIDENCE\ro_tdm_verification_fresh.json
```

Training command writes into the existing `outputs/jepa_medium_node` directory and may overwrite its artifacts if rerun; preserve/copy it first if exact historical outputs are needed. The first command was run fresh for this audit. The RO-TDM checker was run fresh to the evidence directory. The report uses existing recorded training artifacts rather than rerunning training.

## Defensible completion statement

The project has implemented and locally tested the majority of its graph representation and JEPA training software, with functional but limited governance, privacy and resilience demonstrations. Under the documented synopsis-weighted rubric, core software implementation is 76.5% complete. Experimental validation is 50% complete and deployment/security validation is 40% complete. The project is not empirically validated against the synopsis' real-world datasets or headline benchmarks, and the identity, ZKP, formal verification and edge-deployment claims remain prototype-level or outstanding.

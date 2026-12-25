# Live Project Execution and Evidence Demonstration

**Execution date:** 28 November 2026  
**Project root:** `C:\vs_nigga\Dual-Aspect-Graph-JEPA`  
**Python environment:** `.venv_phase4`  
**Evidence directory:** `EVIDENCE/LIVE_DEMO/`

## Executive summary

Experiments in this report were actually run in the project environment using its source code and existing synthetic datasets. The fresh test suite passed 125 of 127 tests; 2 CUDA-only tests were skipped because CUDA was unavailable. Dataset auditing and graph construction ran on the existing medium dataset. A JEPA forward/loss/backward pass was executed on an existing project CSV, and an epoch-10 saved checkpoint plus its saved downstream heads were restored for held-out inference. Differential privacy, Groth16, and RO-TDM demonstrations also ran.

The live threat inference produced 0.933333 accuracy and 0.931582 macro F1 on 75 synthetic test nodes. Identity inference produced 0.346667 accuracy and 0.320707 macro F1 on the same 75 nodes; this is weak. These are prototype results on synthetic data, not validation against real cybersecurity telemetry or proof of the synopsis' research claims.

## Experiment status

| Experiment | Status | Evidence file |
|---|---|---|
| Environment | PASS | `environment.txt` |
| Automated tests | PASS, 2 skipped | `test_results.txt`, `test_duration.txt` |
| Dataset audit | PASS | `dataset_audit.txt`, `dataset_audit_report.json` |
| Graph construction | PASS | `graph_pipeline_output.txt` |
| JEPA forward pass | PASS | `jepa_execution.txt` |
| JEPA loss/backpropagation | PASS | `jepa_execution.txt` |
| Checkpoint restore and inference | PASS | `training_and_checkpoint.txt` |
| Threat inference | PASS, prototype metric | `threat_detection_inference.txt` |
| Identity inference | PASS, weak result | `identity_assurance.txt` |
| Differential privacy release | PASS, narrow synthetic aggregate | `differential_privacy.txt`, `dp_release.json` |
| Groth16 proof generation/verification | PASS, local demo only | `zkp_demo.txt`, `zkp_demo_result.json` |
| Nova | NOT AVAILABLE | No Nova implementation found |
| RO-TDM policy | PASS, executable checks | `ro_tdm_demo.txt` |

“PASS” means the corresponding command/code path executed and its stated checks succeeded. It does not mean the full research objective is validated or production-ready.

## Newly executed experiments

1. Environment inspection in `.venv_phase4`: Python 3.11.9, PyTorch 2.15.0+cpu, PyG 2.8.1, CUDA unavailable.
2. Full unittest suite: 127 total, 125 passed, 0 failed, 2 skipped. The skipped tests are optional GPU execution and CUDA training smoke test.
3. `DatasetAuditor.audit` on all 15 existing medium run CSVs: 3,117 events (2,392 normal, 725 suspicious), 0 missing cells, 0 duplicate rows, 0 graph schema errors, 0 non-finite tensors, 0 run/entity/temporal overlap, and leakage-free true. Two windows are marked sparse by the auditor.
4. Graph construction on those existing CSVs: 117 graph windows across train/validation/test (72/25/20), 2,095 summed node instances and 3,117 summed edge instances. Detailed node and relation counts are in the graph output.
5. JEPA forward/loss/backprop using a 247-event existing training CSV: 264-dimensional context, target and prediction latents; finite loss 0.450470835; all 200 context encoder and 10 predictor parameters received finite gradients; no target encoder gradients.
6. Epoch-10 checkpoint loaded via `CheckpointManager.load_checkpoint`: 3,466,619 bytes; model weights exactly matched the checkpoint payload after restore; an inference over a held-out run produced finite output. This checkpoint predates embedded model metadata, so architecture association was checked against CLI configuration and load compatibility.
7. Saved threat and identity heads were restored and scored against existing held-out test runs. The report contains per-node inputs, labels, predictions, scores, confusion matrices and metrics.
8. DP script released a noisy category-count vector from an existing synthetic training CSV at epsilon 1.0.
9. Groth16 demo generated and verified an allowed proof and verified denial for an above-threshold risk witness. Its serialized proof object was 723 bytes; wall time was 3.265 s. The demo does not save a standalone proof JSON file. The setup is explicitly an insecure single-party local demonstration.
10. RO-TDM accepted expected risk escalation/outage behavior, rejected out-of-range threat score input without corrupting state, and forced Lockdown for an invalid cached policy.

## Previously recorded results used

- The 10-epoch JEPA model checkpoint, training history and governance head weights already existed under `outputs/jepa_medium_node/`. Training was **not rerun**. The checkpoint restore and subsequent inference were newly executed.
- Root training history records final train loss 0.030293889 and validation loss 0.036275096 at epoch 10.
- The threat and identity heads were previously trained and saved; their new test inference was performed in this demonstration.
- Existing dataset files and manifest were read without regeneration or modification.
- The existing compiled Circom R1CS, WASM, and proving/verification keys were used. `npm run demo` was newly executed and refreshed `privacy_zkp/build/demo_result.json`; the run's result is also copied to `EVIDENCE/LIVE_DEMO/zkp_demo_result.json`.

## Source-code inspection only / not demonstrated

- Nova: no implementation or runtime was found; therefore not available.
- Real ACT-KingKong, SCADA/OT or other production cyber data: not available; the event data here is synthetic.
- Edge hardware, sub-50 ms end-to-end authorization, theorem-prover formal verification, privacy compliance certification, repeated-seed benchmarks and synopsis headline claims were not demonstrated.
- Colab/Kaggle hosted execution was not performed in this live run.
- No screenshots were generated; the evidence consists of terminal logs and machine-readable artifacts.

## Failed attempts and corrections

- Initial environment capture could not write because `EVIDENCE/LIVE_DEMO` did not exist; the folder was created and the command rerun successfully.
- The first dataset-audit script invocation lacked repository root on `sys.path`; it was corrected. The next attempt also wrote to a text file held open by `Tee-Object`; the duplicate write was removed and the auditor completed successfully.
- The checkpoint and threat demo scripts initially attempted to write to their own open terminal-capture files; those duplicate writes were removed and the commands rerun successfully.
- The graph pipeline driver had the same self-write/capture file-lock issue; the duplicate write was removed and the graph construction reran successfully.
- The checkpoint demo initially printed a Unicode arrow unsupported by the Windows console; it was escaped and the checkpoint restore/inference reran successfully.
- Windows' legacy console encoding rejected Unicode arrows in one checkpoint log; output was escaped for console compatibility and the restored inference completed.
- The first Groth16 capture used paths relative to the repository while launched inside `privacy_zkp`; paths were corrected and the demo was rerun from the repository root. The successful run and timing are captured.
- PyTorch emitted a `FutureWarning` about deprecated `torch.jit.script` during graph/model commands; execution succeeded. No core project source was modified to suppress it.

## Interpretation and limitations

The live JEPA forward/backward pass used a newly initialized model to test the full gradient path; it is not an extra trained result. The separate checkpoint inference used previously trained weights. The threat head's 93.3% accuracy is based on 75 nodes from three synthetic test runs and should not be read as a real-world detection benchmark. The identity result is poor. DP applies only to event-category count release. The Groth16 demo uses a one-party local setup and no production trusted ceremony. RO-TDM checks executable policy behavior; neither its live cases nor its finite enumerator constitute theorem-prover proof.

## Reproduction

See `EVIDENCE/LIVE_DEMO/README.md` for exact commands and output file mapping. Raw outputs are retained in that directory, including scripts used to run project APIs against existing inputs.

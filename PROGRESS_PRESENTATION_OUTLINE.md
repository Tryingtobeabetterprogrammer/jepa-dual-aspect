# Progress presentation outline (10 slides)

## 1. Project title and problem statement

- Title: Dual-Aspect Graph-JEPA.
- Problem: human, machine and AI-team identities plus threat detection in Industry 5.0 behavior graphs; privacy and disconnected-operation constraints.
- Suggested visual: synopsis problem-to-system diagram; clearly label desired outcomes as objectives.
- Evidence: original synopsis abstract/problem statement.

## 2. Research objectives

- Present the five synopsis objectives: graph schema; JEPA engine; dual heads; PP-AAP; RO-TDM and edge validation.
- Separate implemented software from empirically validated claims.
- Suggested visual: objective matrix with status colors and footnote that colors reflect repository evidence.

## 3. System architecture

- Ingestion → typed graph/features → Att-LPA context/target → HGT/JEPA → threat/identity probes → DP/ZKP/governance policy.
- Suggested visual: draw a simple architecture using the actual root modules; mark privacy/governance links as prototype.
- Evidence: `src/` package map and model source.

## 4. Graph data pipeline

- Eight node types, twelve relations; synthetic scenario generator, run-based splits and leakage auditing.
- Medium audit: 3,117 events, 117 temporal windows, 15 runs; no cross-split run/entity/temporal overlap.
- Suggested visual: graph schema plus split/audit table; use synthetic label on every example.
- Evidence: `data/expanded_v12/medium/audit_summary.md`.

## 5. JEPA architecture and training

- HGT context/target encoders, EMA target, predictor and masked Smooth L1 objective.
- 10 CPU epochs; train loss 0.030294 and validation loss 0.036275; 8/8 train patches valid per epoch.
- Suggested visual: context-target architecture and genuine training-loss plot from `EVIDENCE/local_training_metrics.jsonl`.
- Evidence: tests, training log and checkpoint inventory.

## 6. Implemented downstream heads

- Threat probe: 93.33% accuracy / 0.932 macro F1 on 75 synthetic test nodes.
- Identity probe: 34.67% accuracy / 0.321 macro F1; weak exploratory result.
- Suggested visual: confusion matrices from saved evaluation artifacts; show test count and baseline caveat beside metrics.
- Demo: run `scripts/train_jepa.py` with a preserved output directory.

## 7. Privacy and governance components

- DP: epsilon 1 synthetic event-count release; state sensitivity assumption.
- Groth16: Circom/SnarkJS demo, one-party local setup; Nova absent.
- RO-TDM: five states and finite checker, 3,240 cases; not theorem-prover proof.
- Suggested visual: privacy data flow and RO-TDM state diagram; mark demonstration/prototype.

## 8. Test and experimental evidence

- Fresh suite: 125 passed, 2 CUDA tests skipped, 0 failures (127 total).
- Recorded local CPU run, dataset audit and checkpoints; distinguish local artifact evidence from hosted Colab/Kaggle provenance.
- Suggested visual: test summary excerpt, dataset audit excerpt and checkpoint inventory summary.

## 9. Completion percentage and calculation

- Core software: 76.5%; experimental validation: 50%; deployment/security validation: 40%.
- Explain weighted score formula and that the three denominators represent different scopes.
- Suggested visual: score bar chart and a small table of rubric weights; use exact `COMPLETION_SCORING.md` numbers.

## 10. Remaining work and roadmap

- Real datasets/adapters; exact Att-LPA reproduction; repeated-seed/baseline comparisons; improve identity assurance; Nova/ceremony; formal proof; edge deployment/latency.
- Suggested visual: milestone roadmap ordered from data/evaluation foundations through security and deployment.
- Close with defensible statement: substantial software prototype, research and deployment claims still under validation.

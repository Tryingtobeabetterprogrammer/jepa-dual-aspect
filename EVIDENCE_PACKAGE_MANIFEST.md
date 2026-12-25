# Evidence package manifest

Archive: `Dual_Aspect_Graph_JEPA_Evidence_Package.zip`  
Prepared 28 November 2026. The archive is a curated evidence subset; large datasets, duplicate Colab/Kaggle copies, and checkpoint binaries are excluded.

## Included files

- `PROJECT_COMPLETION_EVIDENCE_REPORT.md` — academic review report, conclusions and limitations.
- `SYNOPSIS_EVIDENCE_MATRIX.md` — objective-by-objective source/test/artifact/status traceability.
- `COMPLETION_SCORING.md` — explicit rubric, weights, formulas and separate scores.
- `PROGRESS_PRESENTATION_OUTLINE.md` — 10-slide outline with evidence suggestions.
- `REPRODUCTION_INSTRUCTIONS.md` — commands to rerun tests, checker and project experiments.
- `EVIDENCE/README.md` — artifact provenance and missing-evidence notes.
- `EVIDENCE/fresh_unittest_output.txt` — fresh local unit test output (127 total; 125 passed; 2 skipped).
- `EVIDENCE/test_summary.md` — concise test command/environment/results.
- `EVIDENCE/local_training_metrics.jsonl` — recorded root CPU training loss history.
- `EVIDENCE/local_downstream_metrics.json` — recorded root synthetic held-out probe results.
- `EVIDENCE/medium_dataset_audit.md` and `EVIDENCE/medium_dataset_manifest.json` — data scale/split audit and manifest.
- `EVIDENCE/dp_demo.json` — recorded synthetic count-release demonstration.
- `EVIDENCE/ro_tdm_verification_fresh.json` and stdout copy — fresh finite checker result.
- `EVIDENCE/checkpoint_inventory.md` and `.json` — 51 discovered checkpoint files with paths, byte sizes, origins and load outcomes. Binary checkpoints remain in the repository and are not copied.
- `EVIDENCE/notebook_smoke_evaluation_metrics.json` — one-epoch CPU small-split smoke evaluation, not hosted-runtime evidence.

No screenshots were available. The package does not include datasets, model checkpoint binaries, npm dependencies, or repeated duplicate results. Referenced checkpoints remain at their inventoried paths in the source repository.

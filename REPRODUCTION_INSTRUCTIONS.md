# Evidence reproduction instructions

Run from the repository root in PowerShell with the existing `.venv_phase4` environment.

## Unit tests

```powershell
.\.venv_phase4\Scripts\python.exe -m unittest discover -s tests -v
```

Expected audit run: 127 total, 125 passed, 0 failed, 2 CUDA-only skipped. The actual raw output included with the package is the authority if a future environment differs.

## RO-TDM finite checker

```powershell
.\.venv_phase4\Scripts\python.exe scripts\verify_ro_tdm.py --output EVIDENCE\ro_tdm_verification_fresh.json
```

This enumerates finite state/input classes. It does not prove deployed-system correctness.

## Recorded medium training run

The checked-in evidence was generated with:

```powershell
.\.venv_phase4\Scripts\python.exe scripts\train_jepa.py --scale medium --epochs 10 --samples-per-epoch 8 --head-epochs 100 --device cpu --output-dir outputs\jepa_medium_node
```

Do not rerun over the original output directory if preserving its exact historical artifacts is important. Choose a new `--output-dir` for reproduction.

## Dataset regeneration

```powershell
.\.venv_phase4\Scripts\python.exe scripts\generate_expanded_dataset.py --scale medium --output-dir data\expanded_v12
```

This may overwrite generated dataset files. Preserve or use a new output directory first.

## Groth16 demonstration

The project README documents `npm install`, `npm run build` and `npm run demo` from `privacy_zkp`. The audit did not rerun these steps. The local setup is demo-only; use no security-sensitive context and do not interpret a local setup as a trusted ceremony.

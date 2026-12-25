# Dataset Audit Summary (small)

- **Total events**: 583 (Normal: 467, Suspicious: 116, Ratio: 0.199)
- **Total temporal windows**: 26
- **Total window node instances**: 416
- **Total window edge instances**: 583
- **Leakage-free verified**: True
- **Entity ID overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Run overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Temporal overlaps across splits**: 0
- **Duplicate event rows**: 0
- **Empty / sparse windows**: 0 / 2
- **Schema errors / non-finite tensors**: 0 / 0
- **Scenario / action diversity**: 6 scenarios, 16 unique actions

## Split Breakdown

| Split | Runs | Windows | Events | Normal | Suspicious | Susp. Ratio |
|---|---:|---:|---:|---:|---:|---:|
| train | 4 | 18 | 409 | 332 | 77 | 0.1883 |
| val | 1 | 4 | 87 | 65 | 22 | 0.2529 |
| test | 1 | 4 | 87 | 70 | 17 | 0.1954 |

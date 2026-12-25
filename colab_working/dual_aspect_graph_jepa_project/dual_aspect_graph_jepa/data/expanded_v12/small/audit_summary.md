# Dataset Audit Summary (small)

- **Total events**: 595 (Normal: 479, Suspicious: 116, Ratio: 0.195)
- **Total temporal windows**: 26
- **Total window node instances**: 421
- **Total window edge instances**: 595
- **Leakage-free verified**: True
- **Entity ID overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Run overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Temporal overlaps across splits**: 0
- **Duplicate event rows**: 0
- **Empty / sparse windows**: 0 / 1
- **Schema errors / non-finite tensors**: 0 / 0
- **Scenario / action diversity**: 6 scenarios, 18 unique actions

## Split Breakdown

| Split | Runs | Windows | Events | Normal | Suspicious | Susp. Ratio |
|---|---:|---:|---:|---:|---:|---:|
| train | 4 | 18 | 417 | 340 | 77 | 0.1847 |
| val | 1 | 4 | 89 | 67 | 22 | 0.2472 |
| test | 1 | 4 | 89 | 72 | 17 | 0.191 |

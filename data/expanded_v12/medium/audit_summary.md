# Dataset Audit Summary (medium)

- **Total events**: 3117 (Normal: 2392, Suspicious: 725, Ratio: 0.2326)
- **Total temporal windows**: 117
- **Total window node instances**: 2095
- **Total window edge instances**: 3117
- **Leakage-free verified**: True
- **Entity ID overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Run overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Temporal overlaps across splits**: 0
- **Duplicate event rows**: 0
- **Empty / sparse windows**: 0 / 2
- **Schema errors / non-finite tensors**: 0 / 0
- **Scenario / action diversity**: 7 scenarios, 18 unique actions

## Split Breakdown

| Split | Runs | Windows | Events | Normal | Suspicious | Susp. Ratio |
|---|---:|---:|---:|---:|---:|---:|
| train | 9 | 72 | 1894 | 1435 | 459 | 0.2423 |
| val | 3 | 25 | 677 | 548 | 129 | 0.1905 |
| test | 3 | 20 | 546 | 409 | 137 | 0.2509 |

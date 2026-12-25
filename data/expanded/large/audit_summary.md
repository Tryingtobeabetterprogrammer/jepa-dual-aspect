# Dataset Audit Summary (large)

- **Total events**: 9741 (Normal: 7739, Suspicious: 2002, Ratio: 0.2055)
- **Total temporal windows**: 365
- **Total window node instances**: 6652
- **Total window edge instances**: 9741
- **Leakage-free verified**: True
- **Entity ID overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Run overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Temporal overlaps across splits**: 0
- **Duplicate event rows**: 0
- **Empty / sparse windows**: 0 / 0
- **Schema errors / non-finite tensors**: 0 / 0
- **Scenario / action diversity**: 8 scenarios, 16 unique actions

## Split Breakdown

| Split | Runs | Windows | Events | Normal | Suspicious | Susp. Ratio |
|---|---:|---:|---:|---:|---:|---:|
| train | 18 | 219 | 5851 | 4745 | 1106 | 0.189 |
| val | 6 | 74 | 1959 | 1502 | 457 | 0.2333 |
| test | 6 | 72 | 1931 | 1492 | 439 | 0.2273 |

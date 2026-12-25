# Dataset Audit Summary (large)

- **Total events**: 9801 (Normal: 7799, Suspicious: 2002, Ratio: 0.2043)
- **Total temporal windows**: 366
- **Total window node instances**: 6661
- **Total window edge instances**: 9801
- **Leakage-free verified**: True
- **Entity ID overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Run overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Temporal overlaps across splits**: 0
- **Duplicate event rows**: 0
- **Empty / sparse windows**: 0 / 1
- **Schema errors / non-finite tensors**: 0 / 0
- **Scenario / action diversity**: 8 scenarios, 18 unique actions

## Split Breakdown

| Split | Runs | Windows | Events | Normal | Suspicious | Susp. Ratio |
|---|---:|---:|---:|---:|---:|---:|
| train | 18 | 219 | 5887 | 4781 | 1106 | 0.1879 |
| val | 6 | 74 | 1971 | 1514 | 457 | 0.2319 |
| test | 6 | 73 | 1943 | 1504 | 439 | 0.2259 |

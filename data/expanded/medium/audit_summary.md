# Dataset Audit Summary (medium)

- **Total events**: 3087 (Normal: 2362, Suspicious: 725, Ratio: 0.2349)
- **Total temporal windows**: 117
- **Total window node instances**: 2090
- **Total window edge instances**: 3087
- **Leakage-free verified**: True
- **Entity ID overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Run overlap across splits**: {'train_val': 0, 'train_test': 0, 'val_test': 0}
- **Temporal overlaps across splits**: 0
- **Duplicate event rows**: 0
- **Empty / sparse windows**: 0 / 2
- **Schema errors / non-finite tensors**: 0 / 0
- **Scenario / action diversity**: 7 scenarios, 16 unique actions

## Split Breakdown

| Split | Runs | Windows | Events | Normal | Suspicious | Susp. Ratio |
|---|---:|---:|---:|---:|---:|---:|
| train | 9 | 72 | 1876 | 1417 | 459 | 0.2447 |
| val | 3 | 25 | 671 | 542 | 129 | 0.1923 |
| test | 3 | 20 | 540 | 403 | 137 | 0.2537 |

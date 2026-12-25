# Phase 4.0 Environment & Kaggle Portability Note

## Local Environment Summary
- **OS:** Windows 11 Home Single Language (64-bit, Build 10.0.26300)
- **CPU / RAM:** 12th Gen Intel Core i3-1215U (6 cores / 8 threads), 7.73 GB RAM
- **GPU / CUDA:** Intel UHD Graphics only (no NVIDIA GPU; CUDA unavailable locally)
- **Isolated Environment:** `.venv_phase4` (`Python 3.11.9`)
- **Installed AI Stack:** `torch==2.15.0+cpu`, `torch-geometric==2.8.1`, `numpy==2.4.6`, `pandas==3.1.1`, `scikit-learn==1.9.1`, `networkx==3.6.1`, `matplotlib==3.11.2`, `tqdm==4.70.1`, `PyYAML==6.0.4`

## Kaggle GPU Runtime Compatibility
- **Recommended Kaggle Runtime:** Kaggle Notebook with **GPU T4 x2** or **P100** accelerator (Linux x86_64, Python 3.10/3.11, pre-installed CUDA-enabled PyTorch).
- **Packages Requiring Separate Installation in Kaggle:** `torch_geometric` is typically not pre-installed in Kaggle's default image. Install it at the top of a Kaggle notebook with:
  ```bash
  pip install -q torch_geometric
  ```
  *(Core `torch_geometric >= 2.8` runs pure-Python `HeteroData` and `HGTConv` cleanly on CUDA without requiring `torch_sparse` or `torch_scatter`.)*
- **Device Portability:** Our Phase 3/3.1 data pipeline (`HeterogeneousGraphConverter`, `BehaviorFeatureEncoder`, `ReverseEdgeBundle`) outputs standard CPU `HeteroData` objects. In Phase 4 training scripts, use:
  ```python
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  ```
  and move `HeteroData` + models via `.to(device)` without any architectural changes.
- **Path Portability:** Always resolve paths relative to `project_root` using `os.path.join(...)` (never hardcode Windows `C:\...` paths).

# Run Dual-Aspect Graph-JEPA in Google Colab

## Files

- `Dual_Aspect_Graph_JEPA_Colab.ipynb` — upload/open this notebook in Colab.
- `dual_aspect_graph_jepa_colab_bundle.zip` — source, scripts, documentation, and the project's synthetic datasets.

## Start the experiment

1. Open [Google Colab](https://colab.research.google.com/) and use **File → Upload notebook** to upload `Dual_Aspect_Graph_JEPA_Colab.ipynb`.
2. In Colab, choose **Runtime → Change runtime type**, select a GPU such as T4 if available, and save. CPU fallback works for small smoke runs.
3. Choose **Runtime → Run all**. On the first setup cell, select `dual_aspect_graph_jepa_colab_bundle.zip` from your computer when the upload dialog appears.
4. The default run is medium scale, 10 JEPA epochs, and 8 sampled patches per epoch. For a faster first check, select small scale in Section 3 and set one epoch and one sample in Section 7.
5. Wait for all cells to finish. The final cell creates and downloads a ZIP containing checkpoints, metrics, plots, audits, configuration, and a run README. It also remains under `/content/dual_aspect_graph_jepa_results/` for the active Colab session. Download it before the runtime is deleted.

You do not need to attach the ZIP as a Kaggle input, mount Google Drive, install PyTorch, or edit project imports. Colab's preinstalled PyTorch is preserved; only missing dependencies are installed. If a cell fails, copy its traceback so the failing step can be fixed.

The project data is synthetic. Scores are exploratory software outputs and do not establish the synopsis benchmark or production security claims.

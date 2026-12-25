# Kaggle upload and run guide

1. In this project folder, locate `Dual_Aspect_Graph_JEPA_Kaggle.ipynb` and `dual_aspect_graph_jepa_kaggle_bundle.zip`.
2. In Kaggle, open **Datasets -> New Dataset**, upload the bundle ZIP or its extracted project files, keep it private if desired, and create the dataset. The notebook accepts either the ZIP or an extracted source tree.
3. Import `Dual_Aspect_Graph_JEPA_Kaggle.ipynb` into Kaggle. In the default starter notebook, use **File -> Import Notebook** and select the provided `.ipynb` file. Confirm it shows the project title and sections. In the right-side **Input** panel, choose **Add Input** and attach the dataset you just created.
4. In Notebook **Settings**, enable GPU if available. Internet is needed only if the runtime is missing a Python dependency. The notebook never installs/replaces PyTorch.
5. Choose `SCALE = 'medium'` in Section 3 for the primary run; use `'small'` for a quick first run. Then select **Run All**.
6. At completion, open Kaggle's **Output** files and download the `dual_aspect_graph_jepa_results` folder or its run ZIP.

The notebook extracts source/data from the attached bundle and uses project code. No Windows paths, local virtual environment, credentials, or manual source copying are needed. Large is optional and may take longer. Kaggle execution and GPU availability must be checked in your own notebook session; see the readiness report.

If a checkpoint is attached as another Kaggle Dataset, it will be discovered automatically. It is resumed only if it includes matching architecture metadata and exact parameter keys/shapes. Legacy checkpoints without metadata are preserved and skipped safely.

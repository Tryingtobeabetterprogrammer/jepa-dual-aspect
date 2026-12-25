"""Create a Google Colab upload-and-run notebook and its project ZIP."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_NOTEBOOK = ROOT / "Dual_Aspect_Graph_JEPA_Kaggle.ipynb"
COLAB_NOTEBOOK = ROOT / "Dual_Aspect_Graph_JEPA_Colab.ipynb"
KAGGLE_BUNDLE = ROOT / "dual_aspect_graph_jepa_kaggle_bundle.zip"
COLAB_BUNDLE = ROOT / "dual_aspect_graph_jepa_colab_bundle.zip"

nb = nbformat.read(KAGGLE_NOTEBOOK, as_version=4)
nb.cells[0].source = """# Dual-Aspect Graph-JEPA — Google Colab\n\nThis notebook trains the current project implementation, evaluates its threat and identity heads, and packages all outputs. To start, upload/open this notebook in Google Colab, choose a GPU runtime if available, then select **Runtime → Run all**. The setup cell will prompt you to upload `dual_aspect_graph_jepa_colab_bundle.zip`; select the ZIP from your computer. The last cell downloads the experiment results ZIP.\n\nThe default is the medium synthetic dataset, 10 JEPA epochs, and 8 sampled patches per epoch. For a quick check, change `SCALE = 'medium'` to `SCALE = 'small'` and reduce the epoch/sample settings in Section 7. Results from synthetic data are exploratory and do not validate the synopsis benchmark claims."""
nb.cells[1].source = "## 1. Colab environment and hardware\n\nColab supplies PyTorch. This setup reports its GPU and only installs missing graph/data/plot libraries; it never replaces PyTorch."
nb.cells[2].source = nb.cells[2].source.replace('Kaggle needs internet enabled', 'Colab needs internet enabled')
nb.cells[3].source = "## 2. Upload and set up the project\n\nThe first run prompts you to choose the project bundle ZIP from your computer. The notebook extracts it into Colab's writable `/content` area and configures imports. No Google Drive mount, Kaggle input, local path, or credential is needed."
nb.cells[4].source = r"""
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
WORK = Path('/content') if Path('/content').exists() else Path.cwd() / 'colab_working'
WORK.mkdir(parents=True, exist_ok=True)
RESULTS_ROOT = WORK / 'dual_aspect_graph_jepa_results'
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
bundle_name = 'dual_aspect_graph_jepa_colab_bundle.zip'
bundle_candidates = list(WORK.glob(bundle_name)) + list(Path.cwd().glob(bundle_name))
try:
    from google.colab import files
except ImportError:
    files = None
if not bundle_candidates and files is not None:
    print('Select the project ZIP when the upload dialog opens.')
    uploaded = files.upload()
    for filename, content in uploaded.items():
        if filename.lower().endswith('.zip'):
            candidate = WORK / Path(filename).name
            candidate.write_bytes(content)
            if candidate.name == bundle_name: bundle_candidates.append(candidate)
if not bundle_candidates:
    raise FileNotFoundError(f'Upload {bundle_name} when prompted, then rerun this cell.')
PROJECT = WORK / 'dual_aspect_graph_jepa_project'
if PROJECT.exists(): shutil.rmtree(PROJECT)
PROJECT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(bundle_candidates[0]) as zf: zf.extractall(PROJECT)
if not (PROJECT / 'src').exists():
    roots = [p for p in PROJECT.iterdir() if p.is_dir() and (p / 'src').exists()]
    if roots: PROJECT = roots[0]
required = ['src/models/jepa_objective.py','src/training/trainer.py','scripts/generate_expanded_dataset.py']
missing_files = [f for f in required if not (PROJECT / f).is_file()]
if missing_files: raise FileNotFoundError(f'Bundle is incomplete: {missing_files}')
sys.path.insert(0, str(PROJECT))
print(json.dumps({'project_root':str(PROJECT),'bundle':str(bundle_candidates[0]),'seed':SEED,'results_root':str(RESULTS_ROOT),'setup':'ok'}, indent=2))
""".strip()
nb.cells[6].source = nb.cells[6].source.replace("PROJECT / 'data' / 'expanded_v12'", "PROJECT / 'data' / 'expanded_v12'")
nb.cells[11].source = "## 6. Checkpoint discovery and compatibility\n\nThe notebook searches the Colab working directory and project folder. It loads a checkpoint only when explicit architecture metadata and exact state-dictionary keys and shapes match. Legacy checkpoints remain untouched and are skipped if their schema cannot be verified."
nb.cells[12].source = nb.cells[12].source.replace("[Path('/kaggle/input'), Path('/kaggle/working'), PROJECT/'outputs']", "[WORK, PROJECT/'outputs']")
nb.cells[13].source = "## 7. JEPA training\n\nDefaults use medium synthetic data, 10 epochs, and eight sampled patches per epoch. Change the settings below for a quick smoke run. The trainer handles context/target sampling, optimizer, EMA updates, validation, and versioned checkpoints. The project trainer does not implement an LR scheduler or early stopping."
nb.cells[-1].source = nb.cells[-1].source.replace(
    "print('Download these from Kaggle: Output panel -> Files -> dual_aspect_graph_jepa_results/')",
    """print('Colab results ZIP:', archive)
try:
    from google.colab import files as colab_files
    colab_files.download(str(archive))
except ImportError:
    print('Outside Colab: download the ZIP from', archive)""",
)
nb.cells[21].source = nb.cells[21].source.replace("download from Kaggle's **Output** panel", "download automatically in Colab when the final cell runs")
nb.cells[-1].source = nb.cells[-1].source.replace("# Kaggle run {RUN_ID}", "# Colab run {RUN_ID}")
nb.metadata["kernelspec"] = {"display_name":"Python 3","language":"python","name":"python3"}
nbformat.validate(nb)
nbformat.write(nb, COLAB_NOTEBOOK)

if not KAGGLE_BUNDLE.exists():
    raise FileNotFoundError(f"Build the existing project bundle first: {KAGGLE_BUNDLE}")
shutil.copy2(KAGGLE_BUNDLE, COLAB_BUNDLE)

(ROOT / "COLAB_UPLOAD_INSTRUCTIONS.md").write_text("""# Run Dual-Aspect Graph-JEPA in Google Colab\n\n## Files\n\n- `Dual_Aspect_Graph_JEPA_Colab.ipynb` — upload/open this notebook in Colab.\n- `dual_aspect_graph_jepa_colab_bundle.zip` — source, scripts, documentation, and the project's synthetic datasets.\n\n## Start the experiment\n\n1. Open [Google Colab](https://colab.research.google.com/) and use **File → Upload notebook** to upload `Dual_Aspect_Graph_JEPA_Colab.ipynb`.\n2. In Colab, choose **Runtime → Change runtime type**, select a GPU such as T4 if available, and save. CPU fallback works for small smoke runs.\n3. Choose **Runtime → Run all**. On the first setup cell, select `dual_aspect_graph_jepa_colab_bundle.zip` from your computer when the upload dialog appears.\n4. The default run is medium scale, 10 JEPA epochs, and 8 sampled patches per epoch. For a faster first check, select small scale in Section 3 and set one epoch and one sample in Section 7.\n5. Wait for all cells to finish. The final cell creates and downloads a ZIP containing checkpoints, metrics, plots, audits, configuration, and a run README. It also remains under `/content/dual_aspect_graph_jepa_results/` for the active Colab session. Download it before the runtime is deleted.\n\nYou do not need to attach the ZIP as a Kaggle input, mount Google Drive, install PyTorch, or edit project imports. Colab's preinstalled PyTorch is preserved; only missing dependencies are installed. If a cell fails, copy its traceback so the failing step can be fixed.\n\nThe project data is synthetic. Scores are exploratory software outputs and do not establish the synopsis benchmark or production security claims.\n""", encoding="utf-8")

(ROOT / "COLAB_READINESS_REPORT.md").write_text("""# Google Colab readiness report

## Included files

- `Dual_Aspect_Graph_JEPA_Colab.ipynb` — Colab runtime detection, one-time project ZIP upload prompt, current project graph/JEPA pipeline, validation, checkpoint safety, downstream evaluation and baselines, plots, optional privacy/governance cells, and results ZIP download.
- `dual_aspect_graph_jepa_colab_bundle.zip` — current source, scripts, documentation, privacy demo source, and existing synthetic small/medium/large datasets.
- `COLAB_UPLOAD_INSTRUCTIONS.md` — beginner upload/run steps.

## Local verification

- Notebook JSON and every code cell's Python syntax validate.
- The source bundle ZIP passed the archive integrity check.
- Executed the notebook's code cells locally on the small synthetic split with one JEPA epoch and one sample: training, validation, checkpoint save/reload, downstream probes, plots, artifact ZIP export, DP audit, and finite RO-TDM checking completed.
- The local test suite previously passed 127 tests; two CUDA-only tests were skipped on this machine.

## Not verified

- The notebook has not been executed on Google's Colab runtime. GPU availability, Google Colab upload widget behavior, internet/package installation, runtime limits, and the browser download prompt must be confirmed by running it in Colab.
- The local smoke run is a software-path check on tiny synthetic data, not a research benchmark. The synopsis performance claims remain unestablished.

The notebook keeps Colab's installed PyTorch and installs only missing PyG/data/plot dependencies. It downloads the final result ZIP at the end; save that ZIP before the temporary Colab runtime is discarded.
""", encoding="utf-8")
print(json.dumps({"notebook":str(COLAB_NOTEBOOK),"bundle":str(COLAB_BUNDLE),"instructions":str(ROOT/"COLAB_UPLOAD_INSTRUCTIONS.md"),"bundle_bytes":COLAB_BUNDLE.stat().st_size}))

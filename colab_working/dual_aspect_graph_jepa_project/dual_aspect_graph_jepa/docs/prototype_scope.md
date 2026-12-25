# Dual-Aspect Graph-JEPA Prototype Scope

The repository implements synthetic behavior event generation and auditing,
typed graph construction, leakage-safe context/target sampling with an Att-LPA
variant, an HGT encoder, latent JEPA prediction, EMA target updates, and a
reproducible training engine.
Run the pretraining workflow with:

```powershell
.\.venv_phase4\Scripts\python.exe scripts\train_jepa.py --scale small --epochs 1 --samples-per-epoch 2 --device cpu
```

The training CLI fits per-node threat and H/M/HM identity probes on frozen JEPA
latents and writes held-out metrics and head weights. Identity one-hot input
features are masked for this downstream evaluation. These are synthetic
prototype probes, not production-ready downstream classifiers.
`src/governance/control_plane.py` includes a deterministic five-state local
trust policy and Laplace count-vector releases with a basic epsilon budget.
These are research prototypes. The repository includes a Groth16 circuit and
demo prover/verifier for threshold-based attestation; it does not include Nova,
a public multi-party ceremony, a theorem-prover verification artifact, or
deployment-grade privacy accounting. The local CSVs are synthetic and do not
support real-world attack-detection accuracy claims.

`kaggle_transfer/kaggle_source.zip` contains the source package and
`kaggle_transfer/medium_dataset.zip` contains the medium split files. The
training CLI selects CUDA automatically when available, so the same command
can run on a Kaggle GPU after those files are placed under `data/expanded_v12`.

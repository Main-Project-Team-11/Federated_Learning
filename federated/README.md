# FedMed Federated Learning Module — Run Manual (Member 3: 30% & 50%)

This manual covers how to run, test, and benchmark the **FedAvg** (30% IID) and **FedProx** (50% Non-IID) federated learning pipelines in `federated/`.

---

## 1. Prerequisites & Environment Setup

Activate or invoke the project virtual environment (`.venv`):

```powershell
# PowerShell (Windows)
.\.venv\Scripts\python.exe --version
```

### Optional Environment Variables (for GPU / Colab / Custom Data Paths)
If your `data_prep/` splits or Chest X-ray images live outside the default workspace paths:

```powershell
$env:FEDMED_DATA_DIR  = "F:\path\to\data_prep"
$env:FEDMED_IMAGE_ROOT = "F:\path\to\FedMed_Data"
```

---

## 2. Generate Non-IID Dirichlet Partitions (Required Once for 50% Runs)

Generate patient-disjoint Non-IID client partitions (`client_1_non_iid`, `client_2_non_iid`, `client_3_non_iid`) from `data_prep/train.parquet`:

```powershell
.\.venv\Scripts\python.exe scripts/stage8_non_iid_partitions.py --alpha 0.5 --num-clients 3 --seed 42
```

Verify the generated report at `data_prep/stage8_non_iid_report.json`.

---

## 3. Run Unit & Integration Tests

Verify FedAvg, FedProx proximal loss, drift reduction, dynamic client scheduling, `TransformerFusion` (2-dim & 8-dim), and data loaders:

```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_federated.py tests/test_vision_and_fusion.py tests/test_aron_50_75.py -v
```

---

## 4. Run a Single Federated Simulation (`federated.run_simulation`)

### A. Fast CPU Smoke Test (Subsampled)
```powershell
.\.venv\Scripts\python.exe -m federated.run_simulation `
  --algo fedprox --mu 0.01 --non-iid `
  --rounds 2 --epochs 1 --max-batches 2 `
  --vit-variant vit_b_32 --no-pretrained --clinical-metrics
```

### B. Full GPU / Colab Run (FedAvg on IID — 30% Baseline)
```powershell
.\.venv\Scripts\python.exe -m federated.run_simulation `
  --algo fedavg --rounds 5 --epochs 2 --clinical-metrics
```

### C. Full GPU / Colab Run (FedProx on Non-IID — 50% Milestone)
```powershell
.\.venv\Scripts\python.exe -m federated.run_simulation `
  --algo fedprox --mu 0.01 --non-iid `
  --rounds 5 --epochs 2 --clinical-metrics `
  --weights-dir outputs/fedprox_run/weights `
  --output-log-path outputs/fedprox_run/federated_training_log.json `
  --output-model-path outputs/fedprox_run/best_global_model.pt
```

### Key CLI Flags
| Flag | Default | Description |
|---|---|---|
| `--algo` / `--algorithm` | `fedavg` | Aggregation/optimization algorithm (`fedavg` or `fedprox`) |
| `--mu` | `0.01` | FedProx proximal regularization coefficient $\mu$ |
| `--non-iid` | `False` | Load Stage 8 Non-IID Dirichlet client partitions |
| `--fusion-type` | `transformer` | Multimodal fusion head (`transformer` or `concat`) |
| `--vit-variant` | `vit_b_16` | Torchvision ViT backbone (`vit_b_16`, `vit_b_32`, etc.) |
| `--no-pretrained` | `False` | Skip ImageNet weights (offline/fast testing) |
| `--client-fraction` | `1.0` | Fraction of clients sampled per round in `(0, 1]` |
| `--clinical-metrics` | `False` | Compute ROC-AUC, Sensitivity, Specificity, and F1 per round |
| `--max-batches` | `None` | Cap batches per epoch for quick CPU verification |
| `--weights-dir` | `weights` | Directory for per-round JSON stats and plots |
| `--output-log-path` | `federated_training_log.json` | Output path for round history JSON |
| `--output-model-path` | `best_global_model.pt` | Output path for best global checkpoint |
| `--hide-weights` | `False` | Suppress verbose parameter broadcast/upload logs |

---

## 5. Run Controlled FedAvg vs. FedProx Comparison (`federated.compare_algorithms`)

Runs **FedAvg** and **FedProx** on Non-IID partitions starting from the **identical initial checkpoint** (`outputs/shared_init_model.pt`) and generates side-by-side metrics and plots:

### Fast CPU Smoke Test
```powershell
.\.venv\Scripts\python.exe -m federated.compare_algorithms `
  --rounds 2 --epochs 1 --max-batches 2 `
  --vit-variant vit_b_32 --no-pretrained --clinical-metrics --mu 0.05
```

### Full GPU / Colab Benchmark
```powershell
.\.venv\Scripts\python.exe -m federated.compare_algorithms `
  --rounds 5 --epochs 2 --clinical-metrics --mu 0.01
```

### Generated Comparison Outputs
- `outputs/fedavg_non_iid/` — FedAvg log, best checkpoint, per-round `weights/` stats & 6 plots
- `outputs/fedprox_non_iid/` — FedProx log, best checkpoint, per-round `weights/` stats & 6 plots
- `outputs/fedavg_vs_fedprox_comparison.json` — Combined summary (val loss, accuracy, AUC, mean client drift $L_2$, pairwise divergence, deltas)
- `outputs/fedavg_vs_fedprox_comparison.png` — 2×2 comparison figure

---

## 6. Standalone Metrics & Visualization Commands

Re-print metrics or regenerate plots from an existing simulation run:

```powershell
.\.venv\Scripts\python.exe -m federated.metrics --log federated_training_log.json --weights weights
.\.venv\Scripts\python.exe -m federated.visualize --log federated_training_log.json --weights weights
```

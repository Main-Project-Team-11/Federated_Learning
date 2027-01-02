# FedMed â€” Akash 75% ViT Benchmark Report

**Author / Scope:** Akash (Module 2 â€” Multimodal Vision & Model Architecture)
**Branch:** `feature/akash-75pct`
**Status:** Efficiency benchmark **COMPLETED** Â· Pilot federated benchmark **COMPLETED (preliminary only)** Â· Full-data diagnostic benchmark **PENDING**

> **Tracked Evidence Artifacts (sanitized aggregate JSON summaries):**
> - [`benchmark_results/vit_75pct/efficiency_summary.json`](benchmark_results/vit_75pct/efficiency_summary.json)
> - [`benchmark_results/vit_75pct/pilot_summary.json`](benchmark_results/vit_75pct/pilot_summary.json)
>
> Full runtime artifacts, checkpoints, `.csv` tables, and `.png` plots remain locally under the gitignored `outputs/vit_benchmark/` directory (not committed because `.gitignore` excludes `outputs/`, `*.pt`, `*.csv`, and `*.png`).

---

## 1. Experimental Setup

| Parameter | Efficiency Mode | Pilot Mode *(Preliminary)* |
|---|---|---|
| **GPU / Device** | `NVIDIA GeForce RTX 2050` (`4,095.5 MiB` total VRAM) | `NVIDIA GeForce RTX 2050` (`4,095.5 MiB` total VRAM) |
| **PyTorch / Torchvision** | `2.10.0+cu130` / `0.25.0+cu130` | `2.10.0+cu130` / `0.25.0+cu130` |
| **Numerical Precision** | `torch.float32` | `torch.float32` |
| **Dataset** | MIMIC Stage 9 (`data/processed/mimic_stage9`, 0 missing images) | MIMIC Stage 9 (`data/processed/mimic_stage9`, 0 missing images) |
| **Clinical Features** | 8 (`age`, `sex`, `spo2`, `resp_rate`, `heart_rate`, `temp_c`, `sbp`, `dbp`) | 8 (`age`, `sex`, `spo2`, `resp_rate`, `heart_rate`, `temp_c`, `sbp`, `dbp`) |
| **Fusion Module** | `TransformerFusion` (`fusion_type="transformer"`) | `TransformerFusion` (`fusion_type="transformer"`) |
| **Pretraining** | `pretrained=False` (all variants) | `pretrained=False` (all variants) |
| **Seed** | `42` | `42` |
| **Warm-up / Timing Iters** | `5` / `20` (with `torch.cuda.synchronize()`) | N/A (wall-clock round timing) |
| **FL Algorithm / Config** | Theoretical estimate: `3` clients, `5` rounds | `FedProx`, `mu=0.01`, `Non-IID` (`alpha=0.5`), `3` clients |
| **Rounds / Epochs / Batch** | `batch_size=4` (`B=1` for single-sample latency) | `2` rounds, `1` local epoch, `batch_size=4`, `eval_batch_size=16` |
| **Training Batch Cap** | N/A | `max_batches=10` (`40` samples/client/epoch; `240` total visits) |
| **Optimizer / LR** | `Adam`, `lr=1e-4`, `weight_decay=1e-4` | `Adam`, `lr=1e-4`, `weight_decay=1e-4` |
| **Training `pos_weight`** | `2.062762` (`5,916 / 2,868`, train split only) | `2.062762` (`5,916 / 2,868`, train split only) |
| **Generated Timestamp** | `2027-01-02T07:19:06` | `2027-01-02T07:28:09` |

### Verified MIMIC Stage 9 Dataset & Non-IID Partitions

| Split / Client | Samples | Unique Patients | Positive (Pneumonia) | Negative | Prevalence | Majority Baseline Acc | Missing Images |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 8,784 | 4,054 | 2,868 | 5,916 | 32.65% | 0.6735 | 0 |
| `val` | 1,881 | 868 | 617 | 1,264 | 32.80% | 0.6720 | 0 |
| `test` | 1,959 | 870 | 622 | 1,337 | 31.75% | 0.6825 | 0 |
| `client_1_non_iid` | 764 | 311 | 382 | 382 | 50.00% | 0.5000 | 0 |
| `client_2_non_iid` | 7,332 | 3,459 | 2,199 | 5,133 | 29.99% | 0.7001 | 0 |
| `client_3_non_iid` | 688 | 284 | 287 | 401 | 41.72% | 0.5828 | 0 |

* **Patient isolation verified:** `trainâˆ©val=0`, `trainâˆ©test=0`, `valâˆ©test=0`, `client_1âˆ©client_2=0`, `client_1âˆ©client_3=0`, `client_2âˆ©client_3=0`, `sum(clients) == 8,784 == train`.
* **Derived class weight:** $\text{pos\_weight} = \frac{5{,}916}{2{,}868} = 2.062762$ (computed strictly on the MIMIC training split; legacy NIH/CheXpert `18.60` was **not** reused).
* **Missing clinical values in train:** `resp_rate=11`, `temp_c=341`, `sbp=117`, `dbp=117` (z-score normalized using train-fitted `clinical_stats.json`, then imputed to `0.0` via `np.nan_to_num`).

---

## 2. Computational Efficiency Results (`mode=EFFICIENCY`)

All values measured on the complete FedMed `MultimodalNet` (`num_clinical_features=8`, `fusion_type="transformer"`, `img_embed_dim=256`, `clin_embed_dim=64`, `fused_dim=256`, `pretrained=False`). Latency values are **median Â± std (ms)** across 20 timed iterations after 5 warm-up iterations.

### Model Footprint

| Variant | Total Params | Trainable Params | Param Red. vs `vit_b_16` | Raw `state_dict` (B / MiB) | Serialized `.pt` (B / MiB) | Ckpt Red. vs `vit_b_16` |
|---|---:|---:|---:|---:|---:|---:|
| `vit_b_16` | 86,608,289 | 86,608,289 | 0.00% | 346,433,420 / 330.38 | 346,512,429 / 330.46 | 0.00% |
| `vit_b_32` | 88,264,865 | 88,264,865 | -1.91% | 353,059,724 / 336.70 | 353,138,733 / 336.78 | -1.91% |
| `vit_s_16` | 22,376,993 | 22,376,993 | **74.16%** | 89,508,236 / 85.36 | 89,587,245 / 85.44 | **74.15%** |
| `vit_t_16` | 6,186,593 | 6,186,593 | **92.86%** | 24,746,636 / 23.60 | 24,825,389 / 23.68 | **92.84%** |

*(All variants carry `264` buffer bytes from `BatchNorm1d` statistics in `ClinicalEncoder`.)*

### Latency, Throughput & Peak Allocated CUDA Memory

| Variant | Batch Fwd (ms, B=4) | B=1 Inf (ms) | B=1 Inf + Attn (ms) | Batch Train Step (ms, B=4) | Train Speedup vs `vit_b_16` | Inf Throughput (img/s) | Peak Inf VRAM (MiB) | Peak Train VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vit_b_16` | 64.73 Â± 0.80 | 20.98 Â± 0.21 | 20.73 Â± 0.17 | 267.84 Â± 2.28 | 1.00Ã— | 61.79 | 372.74 | 1,677.58 |
| `vit_b_32` | 21.02 Â± 0.21 | 8.70 Â± 0.09 | 8.91 Â± 0.23 | 124.90 Â± 0.89 | 2.14Ã— | 190.29 | 365.70 | 1,706.03 |
| `vit_s_16` | 20.75 Â± 0.09 | 8.38 Â± 0.66 | 8.78 Â± 0.58 | 87.78 Â± 0.34 | 3.05Ã— | 192.77 | 123.11 | 535.40 |
| `vit_t_16` | 10.00 Â± 1.32 | 9.10 Â± 0.20 | 19.20 Â± 0.36 | 41.91 Â± 6.44 | 6.39Ã— | 400.04 | 51.59 | 218.54 |

*Note on `vit_t_16` B=1 attention latency:* Enabling `need_weights=True` bypasses PyTorch's fused SDPA kernel and dispatches eager `MultiheadAttention`, causing proportionally higher kernel-launch overhead at `hidden_dim=192` (`19.20 ms` vs `9.10 ms`).

---

## 3. Theoretical Federated Communication Overhead (3 Clients)

Computed from raw `state_dict` tensor payload bytes (`parameters + buffers`). Each round comprises 3 server-to-client broadcasts and 3 client-to-server uploads (`6 Ã— raw_state_dict_bytes`).

| Variant | Raw Payload (B) | Broadcast / Round (B / MiB) | Upload / Round (B / MiB) | Combined / Round (B / MiB) | Est. 5 Rounds (B / MiB) | Reduction vs `vit_b_16` |
|---|---:|---:|---:|---:|---:|---:|
| `vit_b_16` | 346,433,420 | 1,039,300,260 / 991.15 | 1,039,300,260 / 991.15 | 2,078,600,520 / 1,982.31 | 10,393,002,600 / 9,911.54 | 0.00% |
| `vit_b_32` | 353,059,724 | 1,059,179,172 / 1,010.11 | 1,059,179,172 / 1,010.11 | 2,118,358,344 / 2,020.22 | 10,591,791,720 / 10,101.12 | -1.91% |
| `vit_s_16` | 89,508,236 | 268,524,708 / 256.09 | 268,524,708 / 256.09 | 537,049,416 / 512.17 | 2,685,247,080 / 2,560.85 | **74.16%** |
| `vit_t_16` | 24,746,636 | 74,239,908 / 70.80 | 74,239,908 / 70.80 | 148,479,816 / 141.60 | 742,399,080 / 708.01 | **92.86%** |

> **Important:** FedMed currently simulates federated learning locally on one machine. These figures are **theoretical raw tensor payload estimates** only and exclude serialization/transport headers, compression, and real network bandwidth or latency.

---

## 4. Controlled Pilot Diagnostic Results (`mode=PILOT` â€” Preliminary Only)

> **PRELIMINARY PILOT DISCLOSURE:**
> - Trained for **2 communication rounds Ã— 1 local epoch Ã— `max_batches=10` Ã— `batch_size=4`** (`40` samples/client/epoch; **`240` total training sample-visits** across all 3 clients and 2 rounds) from **random initialization (`pretrained=False`)**.
> - **Truncated per-round validation:** `run_federated_simulation` passes `max_batches=10` to both training and per-round validation, so checkpoint selection (`lowest_val_loss`) used a truncated validation subset.
> - **Full final evaluation:** Reported `Val` (`N=1,881`) and `Test` (`N=1,959`) metrics below were evaluated on the **complete** held-out splits at threshold `0.5`.
> - **Non-identical pilot training subsets (RNG disclosure):** Calling `seed_everything(42)` ensured reproducible per-variant runs and identical client participation (`[1, 2, 3]`), **but** each ViT architecture consumed a different amount of global PyTorch RNG state during initialization (`torch.randperm(10)[:5]` diverged across all 4 variants). Because `DataLoader(shuffle=True)` draws from the global RNG during iteration, the 4 pilot runs did **not** see the exact same 40-sample subsets. Accordingly, this pilot is **not** a fully controlled, definitive diagnostic architecture comparison.

### Full Validation Evaluation (`N=1,881`, prevalence `32.80%`, majority baseline `0.6720`)

| Variant | Val Loss | Val AUC | Val Acc | Sens | Spec | Prec | F1 | Confusion `(TP/FP/TN/FN)` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `vit_b_16` | 0.6343 | 0.4981 | 0.6720 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | `0 / 0 / 1264 / 617` |
| `vit_b_32` | 0.6931 | 0.4622 | 0.5231 | 0.2917 | 0.6361 | 0.2813 | 0.2864 | `180 / 460 / 804 / 437` |
| `vit_s_16` | 0.6967 | 0.5331 | 0.4545 | 0.6240 | 0.3718 | 0.3265 | 0.4287 | `385 / 794 / 470 / 232` |
| `vit_t_16` | 0.6340 | 0.5406 | 0.6720 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | `0 / 0 / 1264 / 617` |

### Full Test Evaluation (`N=1,959`, prevalence `31.75%`, majority baseline `0.6825`) & Timing

| Variant | Round Time (s) | Total Time (s) | Peak FL VRAM (MiB) | Test Loss | Test AUC | Test Acc | Sens | Spec | Prec | F1 | Confusion `(TP/FP/TN/FN)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `vit_b_16` | 45.35 | 90.69 | 4,313.78\* | 0.6264 | 0.4823 | 0.6825 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | `0 / 0 / 1337 / 622` |
| `vit_b_32` | 17.59 | 35.17 | 4,395.93\* | 0.6899 | 0.5147 | 0.5539 | 0.3505 | 0.6485 | 0.3169 | 0.3328 | `218 / 470 / 867 / 404` |
| `vit_s_16` | 8.97 | 17.94 | 1,145.94 | 0.6986 | 0.5245 | 0.4538 | 0.6865 | 0.3456 | 0.3280 | 0.4439 | `427 / 875 / 462 / 195` |
| `vit_t_16` | 6.08 | 12.17 | 382.05 | 0.6354 | 0.4647 | 0.6825 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | `0 / 0 / 1337 / 622` |

\* *Peak allocated memory during `run_federated_simulation` exceeds isolated single-model training peak (`1,678â€“1,706 MiB`) and spills over physical `4,095.5 MiB` VRAM via WDDM shared memory because the simulation loop holds `global_model`, `pre_round_global_sd`, `global_params_ref`, `local_model`, and uploaded `client_weights` concurrently on CUDA.*

### Majority-Class Collapse Observation
Both `vit_b_16` and `vit_t_16` predicted **exclusively Non-Pneumonia (`0`)** at threshold `0.5` (`TP=0, FP=0, TN=1337, FN=622` on test), matching the exact majority-class baseline accuracy (`0.6825`) with `0.0000` sensitivity and `0.0000` F1. This is typical of under-trained, randomly initialized transformers after only 240 total sample-visits and **must not** be interpreted as clinically meaningful behavior or evidence against either architecture. None of the pilot results represent clinically acceptable diagnostic performance.

---

## 5. Conclusions

* **Proven computational & communication gains:**
  * `vit_s_16` reduces parameters, checkpoint size, and theoretical FL communication by **74.16%**, cuts isolated training VRAM by **3.1Ã—** (`535.40` vs `1,677.58 MiB`), and runs training steps **3.05Ã— faster** while preserving the `14Ã—14` attention map grid.
  * `vit_t_16` reduces parameters and communication by **92.86%**, cuts isolated training VRAM by **7.7Ã—** (`218.54 MiB`), and runs training steps **6.39Ã— faster**.
  * `vit_b_32` runs training steps **2.14Ã— faster** than `vit_b_16`, but is **1.91% larger** in parameters/payload and reduces spatial attention resolution to `7Ã—7`.
* **Preliminary diagnostic status:** All 4 pilot test ROC-AUC scores (`0.4647â€“0.5245`) are near chance because of extreme subsampling (`max_batches=10`) and random initialization. Diagnostic trade-offs remain **unresolved**.
* **Backbone decision:** **`vit_b_16` remains the default backbone.** `vit_s_16` is a promising efficiency candidate and `vit_t_16` is well-suited for resource-constrained experiments, pending full-data diagnostic validation.
* **Pending work:** Full-data diagnostic benchmarking (`--mode full`) has **not** been executed yet.

---

## 6. Reproduction Commands

### Local PowerShell

```powershell
# 1. Computational efficiency benchmark (all 4 variants)
python scripts/benchmark_vit_variants.py --mode efficiency --variants vit_b_16 vit_b_32 vit_s_16 vit_t_16 --device cuda --batch-size 4 --rounds 5 --warmup-iters 5 --timing-iters 20 --seed 42

# 2. Controlled pilot benchmark (subsampled train, full val/test eval)
python scripts/benchmark_vit_variants.py --mode pilot --variants vit_b_16 vit_b_32 vit_s_16 vit_t_16 --device cuda --rounds 2 --epochs 1 --batch-size 4 --eval-batch-size 16 --max-batches 10 --seed 42

# 3. Full-data diagnostic benchmarks (run individually on RTX 2050; matching configs auto-merge)
python scripts/benchmark_vit_variants.py --mode full --variants vit_t_16 --device cuda --rounds 5 --epochs 2 --batch-size 4 --eval-batch-size 16 --seed 42
python scripts/benchmark_vit_variants.py --mode full --variants vit_s_16 --device cuda --rounds 5 --epochs 2 --batch-size 4 --eval-batch-size 16 --seed 42
python scripts/benchmark_vit_variants.py --mode full --variants vit_b_32 --device cuda --rounds 5 --epochs 2 --batch-size 4 --eval-batch-size 16 --seed 42
python scripts/benchmark_vit_variants.py --mode full --variants vit_b_16 --device cuda --rounds 5 --epochs 2 --batch-size 4 --eval-batch-size 16 --seed 42

# 4. Combined targeted regression tests (39/39 passing)
python -m unittest tests/test_vit_attention.py tests/test_lightweight_vit.py tests/test_benchmark_vit.py tests/test_vision_and_fusion.py tests/test_federated.py tests/test_aron_50_75.py -v

# 5. Complete project test discovery (44/45 passing; 1 pre-existing missing data_prep/ error)
python -m unittest discover -s tests -v
```

### Google Colab (Full-Data Diagnostic Benchmarking)

```bash
# In a Colab GPU runtime (T4/L4) with Drive mounted containing FedMed_MIMIC_Splits and extracted images
export FEDMED_IMAGE_ROOT="/content/drive/MyDrive/FedMed_Data"
python scripts/benchmark_vit_variants.py \
  --mode full \
  --variants vit_b_16 vit_b_32 vit_s_16 vit_t_16 \
  --data-dir "/content/drive/MyDrive/FedMed_MIMIC_Splits" \
  --image-root "$FEDMED_IMAGE_ROOT" \
  --output-dir "/content/drive/MyDrive/FedMed_ViT_Benchmark" \
  --device cuda --rounds 5 --epochs 2 --batch-size 16 --eval-batch-size 32 --seed 42
```

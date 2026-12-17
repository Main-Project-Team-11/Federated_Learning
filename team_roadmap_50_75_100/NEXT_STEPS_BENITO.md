# Next Steps for Benito (50% & 75% Milestones)

> [!IMPORTANT]
> ### Mandatory First Step: Read Context & Teammate Docs Before Coding
> Before writing any code, **do not invent mock schemas or hardcode fake metrics**. Read:
> 1. Root [`README.md`](../README.md) — project overview, current status, and golden rule (ground in real code).
> 2. [`data/README.md`](../data/README.md) & [`data/database.py`](../data/database.py) — exact SQLite table schemas (`rounds_history`, `client_metrics`, `model_registry`) and JSON log formats.
> 3. [`README_ROADMAP_OVERVIEW.md`](README_ROADMAP_OVERVIEW.md) — overall 50%/75% architecture.
> 4. **Your spec & teammate 50%/75% docs:**
>    - Your detailed spec: [`benito_inference_ui_eval.md`](benito_inference_ui_eval.md)
>    - Aron's completed data & registry spec: [`aron_data_and_registry.md`](aron_data_and_registry.md)
>    - Akash's vision/fusion spec (provides ViT attention hooks for Grad-CAM): [`akash_multimodal_vision.md`](akash_multimodal_vision.md)
>    - Aswin's FL/privacy spec (produces FedAvg vs FedProx & DP logs): [`aswin_federated_privacy.md`](aswin_federated_privacy.md)

---

## What Aron Already Completed (Available on `feature/aron-50pct`)
- **50% Non-IID Partitions:** `scripts/stage8_non_iid_partitions.py` + `non_iid=True` DataLoader.
- **75% MIMIC 8-Feature Pipeline:** Trained on Colab (`federated_log_mimic.json`, `centralized_log_mimic.json`, `benchmark_comparison.json`, `best_global_model_mimic.pt`, `best_centralized_model_mimic.pt` in Akash's `FedMed_MIMIC_Splits` Drive folder).
- **75% SQLite Registry:** `data/database.py` (`get_rounds_history`, `get_client_metrics`, `list_checkpoints`).

---

## Step-by-Step Action Plan

### Step 1: Sync Repo & Get Drive Artifacts
1. Pull the latest branch:
   ```bash
   git checkout feature/aron-50pct
   git pull origin feature/aron-50pct
   ```
2. Ask **Akash** to share the **`FedMed_MIMIC_Splits`** Google Drive folder with you so you have the real JSON logs and `.pt` checkpoints right away.

### Step 2: 50% Milestone — Streamlit Monitoring Dashboard
*(Follow [`benito_inference_ui_eval.md`](benito_inference_ui_eval.md) Section 3)*
1. Build the Streamlit monitoring app (e.g., `app.py` or `dashboard/monitor.py`).
2. Read real training logs (`federated_training_log.json`, `federated_log_mimic.json`, `centralized_log_mimic.json`, `benchmark_comparison.json`) **and** query [`data/database.py`](../data/database.py) (`get_rounds_history()`, `get_client_metrics()`, `list_checkpoints()`).
3. Display:
   - Global round loss & accuracy curves.
   - Per-hospital client loss matrix (`Client 1`, `Client 2`, `Client 3`).
   - Centralized vs. FedAvg (and Aswin's FedProx once pushed) comparison table & charts.

### Step 3: 75% Milestone — Grad-CAM / ViT Attention Heatmap Engine
*(Follow [`benito_inference_ui_eval.md`](benito_inference_ui_eval.md) Section 4)*
1. Coordinate with **Akash** to use the ViT attention/token hooks from `models/multimodal_net.py`.
2. Build the Grad-CAM / attention overlay generator that takes a Chest X-ray + trained `.pt` checkpoint and renders the highlighted lung consolidation heatmap over the original X-ray.

### Step 4: Verify & Push
1. Test the Streamlit dashboard locally against the real MIMIC JSON logs / `fedmed_registry.db`.
2. Commit and push to your feature branch.


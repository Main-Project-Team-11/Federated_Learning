# Next Steps for Akash (50% & 75% Milestones)

> [!IMPORTANT]
> ### Mandatory First Step: Read Context & Teammate Docs Before Coding
> Before writing any code, **do not guess interfaces or tensor shapes**. Read:
> 1. Root [`README.md`](../README.md) — project overview, current status, and batch contract (`[B, 2]` for NIH/CheXpert, `[B, 8]` for MIMIC).
> 2. [`data/README.md`](../data/README.md) & [`data/multimodal_dataset.py`](../data/multimodal_dataset.py) — how `FEDMED_DATA_DIR`, `FEDMED_IMAGE_ROOT`, `non_iid=True`, and 8-feature clinical vectors work.
> 3. [`README_ROADMAP_OVERVIEW.md`](README_ROADMAP_OVERVIEW.md) — overall 50%/75% architecture.
> 4. **Your spec & teammate 50%/75% docs:**
>    - Your detailed spec: [`akash_multimodal_vision.md`](akash_multimodal_vision.md)
>    - Aron's completed data & registry spec: [`aron_data_and_registry.md`](aron_data_and_registry.md)
>    - Aswin's FL/privacy spec (consumes your `MultimodalNet`): [`aswin_federated_privacy.md`](aswin_federated_privacy.md)
>    - Benito's UI/Grad-CAM spec (consumes your ViT hooks): [`benito_inference_ui_eval.md`](benito_inference_ui_eval.md)

---

## What Aron Already Completed (Available on `feature/aron-50pct`)
- **50% Non-IID Partitions:** `scripts/stage8_non_iid_partitions.py` + `get_client_loader(cid, non_iid=True)`.
- **75% MIMIC 8-Feature Pipeline:** `scripts/stage9_prepare_mimic_splits.py` + auto-detection of `2` vs `8` clinical features in `data/multimodal_dataset.py`.
- **75% SQLite Registry:** `data/database.py` (`fedmed_registry.db`).
- **MIMIC Colab Splits & Checkpoints:** Stored in your Google Drive (`FedMed_MIMIC_Splits`).

---

## Step-by-Step Action Plan

### Step 1: Sync Repo & Share Drive Folder
1. Pull the latest branch:
   ```bash
   git checkout feature/aron-50pct
   git pull origin feature/aron-50pct
   ```
2. **Share `FedMed_MIMIC_Splits`** (and your MIMIC zip folder) in Google Drive with **Aswin** and **Benito** so they can run and test on Colab without filling their local storage.

### Step 2: 50% Milestone — Transformer Encoder Fusion
*(Follow [`akash_multimodal_vision.md`](akash_multimodal_vision.md) Section 3)*
1. Inspect [`models/multimodal_net.py`](../models/multimodal_net.py) and [`models/clinical_encoder.py`](../models/clinical_encoder.py).
2. Replace simple concatenation with a **Transformer Encoder Fusion** layer (`nn.TransformerEncoderLayer`) combining the ViT image embedding and clinical embedding.
3. **Critical contract:** Ensure `MultimodalNet` continues to accept `num_clinical_features=2` (NIH/CheXpert) **and** `num_clinical_features=8` (MIMIC) without breaking `federated/run_simulation.py` or `train_centralized.py`.

### Step 3: 75% Milestone — ViT Attention Hooks & Lightweight ViT
*(Follow [`akash_multimodal_vision.md`](akash_multimodal_vision.md) Section 4)*
1. Add **attention / token hook extraction** on the ViT encoder (e.g., `return_attention=True` or a hook method) so **Benito** can overlay Grad-CAM / attention heatmaps on Chest X-rays.
2. Benchmark a lightweight ViT variant (if needed for faster federated rounds) and document the speed vs. ROC-AUC trade-off.

### Step 4: Verify & Push
1. Run existing unit tests and verify both 2-dim and 8-dim forward passes:
   ```bash
   python -m unittest tests/test_vision_and_fusion.py tests/test_aron_50_75.py
   ```
2. Commit and push your changes to your feature branch and notify **Aswin** (who trains your updated model) and **Benito** (who uses your attention hooks for Grad-CAM).


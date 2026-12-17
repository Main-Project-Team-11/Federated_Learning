# Next Steps for Aswin (50% & 75% Milestones)

> [!IMPORTANT]
> ### Mandatory First Step: Read Context & Teammate Docs Before Coding
> Before writing any code, **do not guess interfaces or data loaders**. Read:
> 1. Root [`README.md`](../README.md) — project overview, current status, and golden rule (ground in real code).
> 2. [`data/README.md`](../data/README.md), [`data/multimodal_dataset.py`](../data/multimodal_dataset.py), & [`data/database.py`](../data/database.py) — how `non_iid=True`, `FEDMED_DATA_DIR`, 8-feature batches, and SQLite logging work.
> 3. [`README_ROADMAP_OVERVIEW.md`](README_ROADMAP_OVERVIEW.md) — overall 50%/75% architecture.
> 4. **Your spec & teammate 50%/75% docs:**
>    - Your detailed spec: [`aswin_federated_privacy.md`](aswin_federated_privacy.md)
>    - Aron's completed data & registry spec: [`aron_data_and_registry.md`](aron_data_and_registry.md)
>    - Akash's vision/fusion spec (provides `MultimodalNet`): [`akash_multimodal_vision.md`](akash_multimodal_vision.md)
>    - Benito's dashboard spec (reads your logged metrics): [`benito_inference_ui_eval.md`](benito_inference_ui_eval.md)

---

## What Aron Already Completed (Available on `feature/aron-50pct`)
- **50% Non-IID Partitions:** `scripts/stage8_non_iid_partitions.py` + `get_client_loader(cid, non_iid=True)`.
- **75% MIMIC 8-Feature Pipeline:** `scripts/stage9_prepare_mimic_splits.py` + auto-detection of `2` vs `8` clinical features in `data/multimodal_dataset.py`.
- **75% SQLite Registry:** `data/database.py` (`log_round`, `log_client_metric`, `register_checkpoint`, `set_active_checkpoint`).

---

## Step-by-Step Action Plan

### Step 1: Sync Repo & Get Colab Drive Access
1. Pull the latest branch:
   ```bash
   git checkout feature/aron-50pct
   git pull origin feature/aron-50pct
   ```
2. Ask **Akash** to share the **`FedMed_MIMIC_Splits`** Google Drive folder with you so you can test 8-feature MIMIC runs in Google Colab without filling your local disk.

### Step 2: 50% Milestone — FedProx on Non-IID Hospitals
*(Follow [`aswin_federated_privacy.md`](aswin_federated_privacy.md) Section 3)*
1. Inspect [`federated/run_simulation.py`](../federated/run_simulation.py), [`federated/server.py`](../federated/server.py), and [`training/client_trainer.py`](../training/client_trainer.py).
2. Implement **FedProx** by adding the proximal regularization term $\frac{\mu}{2}\|w - w^t\|^2$ to the local client loss in `training/client_trainer.py`.
3. Add `--algo fedavg|fedprox` and `--mu` CLI flags to `federated/run_simulation.py`, and add a `--non-iid` flag that calls `get_client_loader(cid, non_iid=True)`.
4. Run `FedAvg` vs `FedProx` on the Non-IID partitions and save the comparison logs so **Benito** can plot them.

### Step 3: 75% Milestone — Opacus Differential Privacy & Registry Logging
*(Follow [`aswin_federated_privacy.md`](aswin_federated_privacy.md) Section 4)*
1. Integrate **Opacus** (`PrivacyEngine`: gradient clipping, Gaussian noise, and $(\varepsilon, \delta)$ privacy budget tracking) into local client training.
2. Wire [`data/database.py`](../data/database.py) into `federated/run_simulation.py` so every round logs `log_round(...)`, `log_client_metric(...)`, and `register_checkpoint(...)` into `fedmed_registry.db`.

### Step 4: Verify & Push
1. Run federated tests:
   ```bash
   python -m unittest tests/test_federated.py tests/test_aron_50_75.py
   ```
2. Commit and push to your feature branch and share the `FedProx` / DP logs with **Benito** for the dashboard.


# Aron — Detailed Task Roadmap (50% → 75% → 100%)
**Roles:** Lead: Data Processing Module (Module 1) | Co-Lead: Model Registry & Management (Module 7) & Experiment Logging (Module 6)
**Official Reference:** Section 4.8 & Table 4.2 | System Architecture: Figure 4.1

---

## 1. Master System Architecture Diagram

```mermaid
flowchart TB
    %% TIER 1: DATA PREPARATION (ARON'S PRIMARY MODULE)
    subgraph TIER1 ["TIER 1: MULTI-SOURCE DATA PREPARATION (Aron's Scope)"]
        direction LR
        RawData["Public Clinical Datasets\n- NIH ChestX-ray14 (Done)\n- CheXpert (Done)\n- MIMIC-CXR & MIMIC-IV (75%)"]
        Pipeline["8-Stage Preprocessing & Cleaning (Done)\n- Frontal view filtering\n- Binary label mapping\n- Zero-leakage patient split"]
        Partitions["Hospital Client Partitions\n- Uniform IID (30% Baseline - Done)\n- Non-IID Dirichlet Skew (50% Milestone)"]
        RawData --> Pipeline --> Partitions
    end

    %% TIER 2: FEDERATED SERVER
    subgraph TIER2 ["TIER 2: CENTRAL FEDERATED SERVER (Aswin)"]
        direction LR
        ServerAgg["Server Aggregator (FedAvg / FedProx / SecAgg)"]
    end

    %% TIER 3: HOSPITAL CLIENTS
    subgraph TIER3 ["TIER 3: SIMULATED HOSPITAL CLIENTS (Akash & Aswin)"]
        direction LR
        ClientC1["Hospital Client 1\n(Local Private Partition)"]
        ClientC2["Hospital Client 2 ... N\n(Local Private Partition)"]
    end

    %% TIER 4: PLATFORM & REGISTRY (ARON'S CO-LEAD MODULE)
    subgraph TIER4 ["TIER 4: PLATFORM & MODEL REGISTRY (Aron & Akash)"]
        direction LR
        RegistryDB[("SQLite Registry Database\nfedmed_registry.db (75%)\n- Checkpoint metadata\n- Training timestamps\n- Test AUC & Accuracy")]
        RollbackEngine["Automated Model Rollback Engine (100%)\n- Validates checkpoint state_dict\n- Programmatic reversion to best round"]
        RegistryDB <--> RollbackEngine
        DashboardUI["Monitoring Dashboard (Benito & Aron)"]
    end

    %% CLEAN UNCONGESTED FLOW
    Partitions ==>|1. Distribute Private Hospital Partitions| ClientC1
    ServerAgg ==>|2. Broadcast Global Model| ClientC1
    ClientC1 ==>|3. Send Model Updates| ServerAgg
    ServerAgg -->|4. Save Checkpoint Weights & Metrics| RegistryDB
    RegistryDB -->|5. Stream Metrics to UI| DashboardUI
```

```text
===================================================================================================================
                       ARON'S SCOPE: DATA PROCESSING & MODEL REGISTRY MODULES
===================================================================================================================

[ TIER 1: DATA PIPELINE (Aron) ]
  +-------------------------------------------------------------------------------------------------------------+
  |  NIH ChestX-ray14  +  CheXpert  +  MIMIC-CXR / MIMIC-IV                                                     |
  |       │                                                                                                     |
  |       ▼                                                                                                     |
  |  8-Stage Data Cleaning Suite ──> Frontal Filtering ──> Binary Labeling ──> Zero-Leakage Patient Split       |
  |       │                                                                                                     |
  |       ▼                                                                                                     |
  |  Hospital Partitions:  [ Uniform IID (30% Done) ]  OR  [ Non-IID Dirichlet Skew (50% Milestone) ]           |
  +------------------------------------------------------+------------------------------------------------------+
                                                         │ Distribute Partitions
                                                         ▼
[ TIER 2 & 3: FEDERATED TRAINING (Aswin & Akash) ]
  +-------------------------------------------------------------------------------------------------------------+
  |  Server aggregates updates from Client 1, Client 2, Client 3 (FedAvg / FedProx)                             |
  +------------------------------------------------------+------------------------------------------------------+
                                                         │ Save Global Weights & Round Metrics
                                                         ▼
[ TIER 4: MODEL REGISTRY & DATABASE (Aron & Akash) ]
  +-------------------------------------------------------------------------------------------------------------+
  |  SQLite Database (fedmed_registry.db)                                                                       |
  |  - Tracks model version IDs, round numbers, test AUC, accuracy, checkpoint paths                           |
  |  - Automated rollback mechanism: restore previous checkpoint if training diverges                           |
  +-------------------------------------------------------------------------------------------------------------+
===================================================================================================================
```

---

## 2. Status at 30% Milestone (COMPLETED & VERIFIED)

You have successfully delivered all foundational data engineering requirements:
- [x] Ingested and harmonized 335,534 records across NIH and CheXpert into an 11-column canonical schema.
- [x] Filtered frontal views and mapped clean binary labels, isolating 118,654 clean model-ready records.
- [x] Implemented and verified the 8 clinical validation checks (0 duplicate IDs, valid ages $\le 105$, 1:1 pairing).
- [x] Created patient-level grouped train/val/test splits (70/15/15) with zero patient leakage.
- [x] Generated 3 uniform client partitions ($C_1$: 27,593, $C_2$: 27,878, $C_3$: 28,225).
- [x] Built PyTorch `MultimodalDataset` with lazy image loading and 5 streaming DataLoaders.

---

## 3. 50% Milestone Deliverables: Non-IID Dirichlet Partitions

### Objective
In real-world federated healthcare, hospitals do not have identical data distributions. For the 50% milestone, you will introduce **statistical heterogeneity (Non-IID partitions)** to test Aswin's FedProx algorithm.

### Key Tasks:
1. **Implement `scripts/stage8_non_iid_partitions.py`**:
   - Use a Dirichlet distribution $\text{Dir}(\alpha)$ to create label skew across the 3 simulated hospital clients.
   - Set Dirichlet concentration parameter $\alpha = 0.5$ (moderate-to-high clinical heterogeneity):
     - **Hospital Client 1 (Specialized Pulmonary Center):** High Pneumonia prevalence (~30%–40% positive cases).
     - **Hospital Client 2 (General Outpatient Clinic):** Low Pneumonia prevalence (~2%–4% positive cases).
     - **Hospital Client 3 (Community Hospital):** Moderate/balanced Pneumonia prevalence (~10%–15% positive cases).
2. **Preserve Patient-Level Isolation**:
   - **Critical invariant:** Even with label skew, all scans belonging to a given `patient_id` must reside on exactly **one** client ($\text{Client}_1 \cap \text{Client}_2 = \emptyset$).
3. **Generate Partition Outputs**:
   - Save `data_prep/client_1_non_iid.parquet` & `.csv`.
   - Save `data_prep/client_2_non_iid.parquet` & `.csv`.
   - Save `data_prep/client_3_non_iid.parquet` & `.csv`.
   - Save `data_prep/stage8_non_iid_report.json`.
4. **Update DataLoader Interface**:
   - Add flag `non_iid=True` in `data/multimodal_dataset.py` `get_client_loader(client_id, non_iid=True)`.

### Code Skeleton (`scripts/stage8_non_iid_partitions.py`):
```python
import numpy as np
import pandas as pd

def generate_non_iid_partitions(train_parquet_path="data_prep/train.parquet", alpha=0.5, num_clients=3):
    df = pd.read_parquet(train_parquet_path)
    # Group by patient to prevent leakage
    patient_labels = df.groupby("patient_id")["binary_label"].max()
    pos_patients = patient_labels[patient_labels == 1].index.values
    neg_patients = patient_labels[patient_labels == 0].index.values

    # Sample Dirichlet proportions for positive and negative patient assignment
    pos_proportions = np.random.dirichlet([alpha] * num_clients)
    # Assign patients to clients according to sampled proportions
    ...
    # Verify zero patient overlap across clients
    assert len(set(c1_pts) & set(c2_pts)) == 0
    return c1_df, c2_df, c3_df
```

---

## 4. 75% Milestone Deliverables: MIMIC-CXR Integration & SQLite Database

### Objective
Expand the multimodal dataset with richer EHR clinical features and establish the relational database backbone for experiment tracking and the model registry.

### Key Tasks:
1. **MIMIC-CXR & Linked MIMIC-IV Clinical EHR Integration**:
   - Implement `scripts/stage9_prepare_mimic.py`.
   - Ingest MIMIC-CXR images and link with MIMIC-IV patient tables (demographics, vital signs: heart rate, body temperature, SpO2).
   - Align columns into our existing 11-column canonical schema (`dataset_source = 'mimic_cxr'`).
2. **SQLite Database Setup (`data/database.py`)**:
   - Create SQLite database `fedmed_registry.db` using Python's built-in `sqlite3` or SQLAlchemy.
   - Define tables for experiment tracking and model registry:
     - `rounds_history`: Round number, global loss, global accuracy, timestamp.
     - `client_metrics`: Client ID, round number, local training loss, sample count.
     - `model_checkpoints`: Version ID, round number, test AUC, accuracy, checkpoint file path, timestamp.

### SQLite Schema Specification:
```sql
CREATE TABLE IF NOT EXISTS model_registry (
    version_id TEXT PRIMARY KEY,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    round_number INTEGER,
    aggregation_method TEXT,        -- "FedAvg" or "FedProx"
    distribution_type TEXT,         -- "IID" or "Non-IID"
    test_accuracy REAL,
    test_roc_auc REAL,
    test_sensitivity REAL,
    test_specificity REAL,
    checkpoint_path TEXT,
    is_active INTEGER DEFAULT 0
);
```

---

## 5. 100% Milestone Deliverables: Automated Model Registry & Rollback

### Objective
Deliver the complete production-grade Model Registry with programmatic version rollback (Module 7).

### Key Tasks:
1. **Checkpoint Rollback Engine (`models/model_registry.py`)**:
   - Implement `rollback_to_checkpoint(version_id: str, target_model: nn.Module) -> nn.Module`:
     - Queries `model_registry` table in `fedmed_registry.db`.
     - Validates that the `.pt` file exists and matches the expected state dictionary architecture.
     - Loads weights into the active model and marks `is_active = 1` in the database.
2. **Complete Data Audit Trail**:
   - Produce final statistics documentation detailing multi-dataset composition (NIH + CheXpert + MIMIC-IV), patient counts, and class balance across all splits.

---

## 6. Aron's Deliverables Summary Table

| Milestone | Deliverable Name | File Outputs | Verified By | Status |
|---|---|---|---|---|
| **30% (Done)** | Data Cleaning & IID Partitions | `canonical_metadata.parquet`, `train.parquet`, `client_1/2/3.parquet` | `verify_pipeline_integration.py` | **COMPLETED** |
| **50% (Done)** | Non-IID Dirichlet Partitions | `scripts/stage8_non_iid_partitions.py`, `client_1/2/3_non_iid.parquet` | `tests/test_aron_50_75.py` | **COMPLETED** |
| **75% (Done)** | MIMIC-CXR/IV (8-Param) & SQLite DB | `scripts/stage9_prepare_mimic_splits.py`, `data/database.py`, Colab MIMIC benchmark (12,624 records; FedAvg ROC-AUC `0.7053` vs Centralized `0.6611`) | `tests/test_aron_50_75.py` & Colab GPU run | **COMPLETED** |
| **100% (Done)** | Model Rollback & Audit Trail | `models/model_registry.py`, `scripts/stage10_dataset_audit_trail.py`, `data_prep/stage10_audit_trail.md` | `tests/test_model_registry.py` | **COMPLETED** |

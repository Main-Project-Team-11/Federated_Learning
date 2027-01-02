# FedMed — Roadmap from 30% to 100% Completion (50% → 75% → 100%)
**Privacy-Preserving Federated Learning for Pneumonia Detection**
**Official Module Division: Section 4.8 & Table 4.2 | System Architecture: Figure 4.1**

Welcome team! This directory contains the structured, modular roadmap taking our project from our verified **30% Milestone** through **50%**, **75%**, and **100% Full System Deployment**.

---

## 1. Master System Architecture Diagram (30% → 50% → 75% → 100%)

Every team member's deliverables connect directly to this tiered architectural blueprint (corresponding to **Figure 4.1** and **Table 4.2**). Every feature is tagged with its target milestone: **`[30%]`** Foundational Baseline · **`[50%]`** Heterogeneity & Monitoring · **`[75%]`** Privacy, MIMIC & Explainability · **`[100%]`** Security, Clinical UI & Packaging.

```mermaid
flowchart TB
    %% TIER 1: DATA PREPARATION
    subgraph TIER1 ["TIER 1: MULTI-SOURCE DATA PREPARATION — Aron"]
        direction LR
        RawData["<b>Public Clinical Datasets</b><br/>• NIH ChestX-ray14 <b>[30%]</b><br/>• CheXpert <b>[30%]</b><br/>• MIMIC-CXR &amp; MIMIC-IV EHR <b>[75%]</b>"]
        Pipeline["<b>8-Stage Preprocessing &amp; Cleaning</b><br/>• 8 clinical validation checks <b>[30%]</b><br/>• Frontal filtering &amp; binary labels <b>[30%]</b><br/>• Zero-leakage 70/15/15 split <b>[30%]</b><br/>• MIMIC-CXR/IV harmonization <b>[75%]</b>"]
        Partitions["<b>Hospital Client Partitions</b><br/>• Uniform IID (3 clients) <b>[30%]</b><br/>• Non-IID Dirichlet skew <b>[50%]</b>"]
        RawData --> Pipeline --> Partitions
    end

    %% TIER 2: FEDERATED SERVER & ORCHESTRATION
    subgraph TIER2 ["TIER 2: CENTRAL FEDERATED SERVER — Aswin"]
        direction LR
        ClientMgr["<b>Client Management</b><br/>• Client registration &amp; sim loop <b>[30%]</b><br/>• Dynamic round scheduling <b>[50%]</b>"]
        Aggregator["<b>Server Aggregation Engine</b><br/>• FedAvg weighted averaging <b>[30%]</b><br/>• FedProx regularization <b>[50%]</b><br/>• Secure Aggregation masking <b>[100%]</b>"]
        GlobalModel["<b>Global Model Coordinator</b><br/>• Weight update &amp; broadcast <b>[30%]</b><br/>• Versioned .pt checkpoints <b>[30%]</b><br/>• Privacy-utility tracking <b>[75%]</b>"]
        ClientMgr --> Aggregator --> GlobalModel
    end

    %% TIER 3: SIMULATED HOSPITAL CLIENTS
    subgraph TIER3 ["TIER 3: SIMULATED HOSPITAL CLIENTS — Patient Data Stays Local"]
        direction LR
        subgraph C1 ["Hospital Client 1"]
            direction TB
            C1_Data["<b>Local Data Partition</b><br/>• Private CXR &amp; clinical data <b>[30%]</b>"]
            C1_Model["<b>Local Multimodal Training (Akash)</b><br/>• ViT-b-16 + Clinical MLP <b>[30%]</b><br/>• Concat FusionClassifier <b>[30%]</b><br/>• Transformer Encoder Fusion <b>[50%]</b><br/>• ViT token hook &amp; lightweight ViT <b>[75%]</b>"]
            C1_Privacy["<b>Client Privacy Engine (Aswin)</b><br/>• Opacus DP: clipping, noise, (ε, δ) <b>[75%]</b><br/>• Cryptographic update masking <b>[100%]</b>"]
            C1_Data --> C1_Model --> C1_Privacy
        end

        subgraph C2 ["Hospital Client 2 ... N"]
            direction TB
            C2_Data["<b>Local Data Partition</b><br/>• Private CXR &amp; clinical data <b>[30%]</b>"]
            C2_Model["<b>Local Multimodal Training (Akash)</b><br/>• ViT-b-16 + Clinical MLP <b>[30%]</b><br/>• Concat FusionClassifier <b>[30%]</b><br/>• Transformer Encoder Fusion <b>[50%]</b><br/>• ViT token hook &amp; lightweight ViT <b>[75%]</b>"]
            C2_Privacy["<b>Client Privacy Engine (Aswin)</b><br/>• Opacus DP: clipping, noise, (ε, δ) <b>[75%]</b><br/>• Cryptographic update masking <b>[100%]</b>"]
            C2_Data --> C2_Model --> C2_Privacy
        end
    end

    %% TIER 4: CLINICAL PLATFORM & DECISION SUPPORT
    subgraph TIER4 ["TIER 4: CLINICAL PLATFORM &amp; DECISION SUPPORT — Benito, Aron &amp; Akash"]
        direction LR
        Dashboard["<b>Monitoring &amp; Eval (Benito &amp; Aron)</b><br/>• Clinical metrics &amp; centralized baseline <b>[30%]</b><br/>• Streamlit live round curves <b>[50%]</b><br/>• Client matrix &amp; FedAvg/FedProx diff <b>[50%]</b>"]
        GradCAM["<b>Explainability (Benito &amp; Akash)</b><br/>• Grad-CAM heatmap engine <b>[75%]</b><br/>• ViT attention lung overlay <b>[75%]</b>"]
        Registry["<b>Model Registry (Aron &amp; Akash)</b><br/>• SQLite fedmed.db metadata <b>[75%]</b><br/>• Automated checkpoint rollback <b>[100%]</b>"]
        PredictionUI["<b>Decision Support Portal (Benito &amp; Akash)</b><br/>• LocalPredictor engine <b>[100%]</b><br/>• CXR upload &amp; confidence badge <b>[100%]</b><br/>• Doctor notes audit log <b>[100%]</b>"]
        Packaging["<b>Production Packaging (All)</b><br/>• Docker-Compose deployment <b>[100%]</b><br/>• Final benchmark report <b>[100%]</b>"]
    end

    %% CLEAN TIER-TO-TIER CONNECTIONS
    Partitions ==>|"1. Distribute Private Partitions"| C1_Data
    Partitions ==>|"1. Distribute Private Partitions"| C2_Data
    GlobalModel ==>|"2. Broadcast Global Weights"| C1_Model
    GlobalModel ==>|"2. Broadcast Global Weights"| C2_Model
    C1_Privacy ==>|"3. Upload DP / Masked Updates"| Aggregator
    C2_Privacy ==>|"3. Upload DP / Masked Updates"| Aggregator
    Aggregator -->|"4. Round Metrics &amp; Logs"| Dashboard
    Aggregator -->|"5. Checkpoints &amp; Metadata"| Registry
    GlobalModel -->|"6. Deploy Active Weights"| PredictionUI
    C1_Model -.->|"7. Attention Token Weights"| GradCAM
    GradCAM -.->|"8. Lung Heatmap Overlay"| PredictionUI
    Registry <-->|"9. Rollback &amp; Audit Sync"| PredictionUI
```

---

## 2. Common Architectural Hierarchy (Figure 4.1 Clean Overview)

```text
===================================================================================================================
                       FEDMED: PRIVACY-PRESERVING MULTIMODAL FEDERATED LEARNING
===================================================================================================================

[ TIER 1: MULTI-SOURCE DATA PREPARATION (Aron) ]
  +-------------------------------------------------------------------------------------------------------------+
  |  NIH ChestX-ray14  +  CheXpert  +  MIMIC-CXR / MIMIC-IV                                                     |
  |       │                                                                                                     |
  |       ▼                                                                                                     |
  |  8-Stage Data Cleaning Suite ──> Frontal Filtering ──> Binary Labeling ──> Zero-Leakage Patient Split       |
  |       │                                                                                                     |
  |       ▼                                                                                                     |
  |  Hospital Partitions:  [ Uniform IID (30% Baseline) ]  OR  [ Non-IID Dirichlet Skew (50% Milestone) ]      |
  +------------------------------------------------------+------------------------------------------------------+
                                                         │ Distribute Partitions
                                                         ▼
[ TIER 2: CENTRAL FEDERATED SERVER (Aswin) ]
  +-------------------------------------------------------------------------------------------------------------+
  |  Client Management          Server-Side Aggregation              Global Model Coordinator                   |
  |  - Register clients         - FedAvg (30% Verified)              - Update global weights                    |
  |  - Dynamic scheduling       - FedProx Regularization (50%)       - Broadcast global model to clients        |
  |  - Coordinate rounds        - Secure Aggregation (100%)          - Save versioned checkpoints (.pt)         |
  +--------------------+-----------------------------------------------------------------+----------------------+
                       │ 1. Broadcast Global Model                                       ▲ 2. Upload Updates
                       ▼                                                                 │    + DP Noise
[ TIER 3: SIMULATED HOSPITAL CLIENTS (Patient Data Stays Local) ]                        │
  +-----------------------------------------------------+   +----------------------------┴------------------------+
  |                   HOSPITAL CLIENT 1                 |   |                  HOSPITAL CLIENT 2 ... N            |
  |                                                     |   |                                                     |
  |  [Local Data Partition]                             |   |  [Local Data Partition]                             |
  |  - Private Chest X-rays + Paired Clinical Data      |   |  - Private Chest X-rays + Paired Clinical Data      |
  |           │                                         |   |           │                                         |
  |           ▼                                         |   |           ▼                                         |
  |  [Local Multimodal Training (Akash)]                |   |  [Local Multimodal Training (Akash)]                |
  |  - Image Encoder (Vision Transformer ViT-b-16)      |   |  - Image Encoder (Vision Transformer ViT-b-16)      |
  |  - Clinical Encoder (MLP on Age, Sex, Vitals)       |   |  - Clinical Encoder (MLP on Age, Sex, Vitals)       |
  |  - Multimodal Fusion Head (BCE Loss)                |   |  - Multimodal Fusion Head (BCE Loss)                |
  |           │                                         |   |           │                                         |
  |           ▼                                         |   |           ▼                                         |
  |  [Privacy Engine (Aswin - 75%)]                     |   |  [Privacy Engine (Aswin - 75%)]                     |
  |  - Differential Privacy via Opacus                  |   |  - Differential Privacy via Opacus                  |
  |  - Gradient Clipping + Gaussian Noise Injection     |   |  - Gradient Clipping + Gaussian Noise Injection     |
  +-----------------------------------------------------+   +-----------------------------------------------------+
                       │
                       ▼ 3. Deploy Trained Global Model to Local Hospital Platform
[ TIER 4: CLINICAL PLATFORM & DECISION SUPPORT (Benito, Aron & Akash) ]
  +-------------------------------------------------------------------------------------------------------------+
  |                                                                                                             |
  |  [A. Hospital Decision Support UI]             [B. Grad-CAM Explainability]                                 |
  |  - Drag-and-drop Chest X-ray upload            - ViT patch attention heatmap overlay                        |
  |  - Clinical parameters input (Age, Sex)        - Highlights suspicious consolidation areas                  |
  |  - Pneumonia prediction & confidence (84%)     - Visual verification for radiologists                       |
  |  - Warning badge for uncertain cases (40%-60%)                                                              |
  |                                                                                                             |
  |  [C. Streamlit Monitoring Dashboard]           [D. SQLite Model Registry (fedmed.db)]                       |
  |  - Live round accuracy & loss curves           - Table of saved checkpoint versions                         |
  |  - Per-hospital training loss matrix           - Test AUC & accuracy records                                |
  |  - Centralized vs Federated comparison         - Automated rollback to previous checkpoint                  |
  |                                                                                                             |
  +-------------------------------------------------------------------------------------------------------------+
===================================================================================================================
```

---

## 3. Official Module Division & Member Responsibility (Table 4.2)

| Module | Primary Scope | Assigned Member(s) |
|---|---|---|
| **1. Data Processing Module** | Ingestion, cleaning, validation, labeling, patient splitting, Non-IID client partitioning (NIH, CheXpert, MIMIC-CXR, MIMIC-IV) | **Aron** |
| **2. Multimodal Model Module** | Vision Transformer (ViT), clinical encoder, multimodal fusion, binary classifier | **Akash** |
| **3. Federated Learning Module** | Simulated hospital clients, local training, server-side FedAvg & FedProx | **Aswin** |
| **4. Privacy and Security Module** | Differential Privacy (Opacus: clipping, noise) & Secure Aggregation | **Aswin** |
| **5. Local Inference & Decision Support Module** | Local hospital inference, predictions, confidence scoring & threshold review | **Benito & Akash** |
| **6. Explainability and Monitoring Module** | Grad-CAM visual attention heatmaps & Streamlit real-time dashboard | **Benito & Aron** |
| **7. Model Registry and Management Module** | Versioned global checkpoints, metadata tracking, and model rollback | **Aron & Akash** |

---

## 4. Progressive Milestone Breakdown: 30% → 50% → 75% → 100%

```text
+---------------------------------------------------------------------------------------------------------+
|                                     FEDMED MILESTONE PROGRESSION                                        |
+---------------------------------------------------------------------------------------------------------+

  [30% MILESTONE — FOUNDATIONAL BASELINE] (COMPLETED & VERIFIED)
    ├── 118,654 clean multimodal records from NIH ChestX-ray14 & CheXpert.
    ├── 8 clinical validation checks passed; 70/15/15 zero-leakage patient-level split.
    ├── 3 simulated hospital client partitions (IID baseline).
    ├── Vision Transformer (ViT-b-16) image encoder + Clinical MLP encoder + Fusion classifier.
    ├── Federated Averaging (FedAvg) central server + multi-round simulation loop.
    ├── Centralized pooled-data baseline training.
    └── Diagnostic evaluation metrics suite (Accuracy, Sensitivity, Specificity, F1, ROC-AUC).

                                      │
                                      ▼
  [50% MILESTONE — HETEROGENEITY, ADVANCED FUSION & MONITORING PLATFORM]
    ├── Aron: Non-IID Dirichlet client partitioning (statistical label/demographic heterogeneity).
    ├── Akash: Transformer Encoder multimodal fusion & clinical latent pathway refinement. [COMPLETED]
    ├── Aswin: FedProx optimization algorithm to counter Non-IID statistical drift.
    └── Benito: First Streamlit Monitoring Dashboard (live rounds, client loss curves, comparison).

                                      │
                                      ▼
  [75% MILESTONE — PRIVACY, CLINICAL EHR INTEGRATION & EXPLAINABILITY]
    ├── Aron: Ingest and harmonize MIMIC-CXR images & linked MIMIC-IV EHR clinical data.
    ├── Akash: ViT attention hooks, lightweight ViTs (vit_s_16/vit_t_16), efficiency & pilot benchmarks [COMPLETED; full-data benchmark PENDING].
    ├── Aswin: Differential Privacy with Opacus (gradient clipping, Gaussian noise, (ε, δ) budgeting).
    └── Benito: Grad-CAM radiographic visual heatmap engine overlaid on Chest X-rays.

                                      │
                                      ▼
  [100% MILESTONE — FULL CLINICAL PLATFORM, SECURITY & PRODUCTION PACKAGING]
    ├── Aron & Akash: SQLite Model Registry with automated checkpoint rollback mechanism.
    ├── Aswin: Cryptographic Secure Aggregation protocol for update masking.
    ├── Benito & Akash: Hospital Decision Support Web UI (CXR upload, confidence flags, notes).
    └── All Members: Docker-Compose one-command containerization & final benchmark report.
```

---

## 5. Member Task Document Navigation

Each team member has a dedicated, self-contained guide specifying their exact 50%, 75%, and 100% deliverables, input/output contracts, and acceptance criteria:

1. **Aron (Data Processing, Logging & Model Registry)**: [`aron_data_and_registry.md`](file:///r:/VSCODE/Main_Project/team_roadmap_50_75_100/aron_data_and_registry.md)
2. **Akash (Vision Transformer, Multimodal Fusion & Local Inference Engine)**: [`akash_multimodal_vision.md`](file:///r:/VSCODE/Main_Project/team_roadmap_50_75_100/akash_multimodal_vision.md)
3. **Aswin (Federated Learning, FedProx, Differential Privacy & Secure Aggregation)**: [`aswin_federated_privacy.md`](file:///r:/VSCODE/Main_Project/team_roadmap_50_75_100/aswin_federated_privacy.md)
4. **Benito (Monitoring Dashboard, Grad-CAM Explainability & Decision Support UI)**: [`benito_inference_ui_eval.md`](file:///r:/VSCODE/Main_Project/team_roadmap_50_75_100/benito_inference_ui_eval.md)

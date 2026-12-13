# Benito — Detailed Task Roadmap (50% → 75% → 100%)
**Roles:** Lead: Local Inference & Decision Support (Module 5) | Lead: Explainability and Monitoring Module (Module 6)
**Official Reference:** Section 4.8 & Table 4.2 | System Architecture: Figure 4.1

---

## 1. Master System Architecture Diagram

```mermaid
flowchart TB
    %% TIER 1 & 2: UPSTREAM SERVER & MODEL
    subgraph UPSTREAM ["TIER 1 & 2: UPSTREAM TRAINED ENGINE"]
        direction LR
        GlobalModel["Trained Global Checkpoint (best_global_model.pt)"]
        AttentionTokens["ViT Spatial Attention Weights (Akash)"]
        RoundLogs["Training History Logs (Aswin)"]
    end

    %% TIER 3 & 4: BENITO'S CORE PLATFORM MODULES
    subgraph BENITO ["TIER 3 & 4: CLINICAL PLATFORM & DECISION SUPPORT (Benito's Scope)"]
        direction TB
        subgraph DASHBOARD ["Module 6: Monitoring Dashboard (50% Milestone)"]
            direction LR
            StreamlitApp["Streamlit Web Platform (app.py)"]
            RoundCurves["Interactive Convergence Charts\n- Loss trajectory\n- Validation accuracy"]
            ClientMatrix["Hospital Client Status Matrix\n- Sample size & local loss"]
            StreamlitApp --> RoundCurves --> ClientMatrix
        end

        subgraph EXPLAIN ["Module 6: Radiographic Explainability (75% Milestone)"]
            direction LR
            GradCAM["Grad-CAM Heatmap Engine\n- Bicubic upsampling to 224x224\n- JET colormap blending\n- Highlights suspicious lung consolidation"]
        end

        subgraph DECISION ["Module 5: Hospital Decision Support Portal (100% Milestone)"]
            direction LR
            CXRUpload["Chest X-ray Drag-and-Drop + Age/Sex"]
            Diagnosis["Pneumonia Prediction + Confidence (e.g. 84.2%)"]
            AlertBadge["Specialist-Review Warning Alert\n(Triggered if 0.40 <= p <= 0.60)"]
            NotesAudit["Doctor Notes Audit Log (SQLite fedmed.db)"]
            CXRUpload --> Diagnosis --> AlertBadge --> NotesAudit
        end
    end

    %% CLEAN UNCONGESTED FLOW
    RoundLogs ==>|1. Stream Real-Time Convergence| StreamlitApp
    AttentionTokens ==>|2. Project Patch Weights| GradCAM
    GlobalModel ==>|3. Deploy Active Weights| Diagnosis
    GradCAM -.->|4. Render Side-by-Side Overlay| Diagnosis
```

```text
===================================================================================================================
                       BENITO'S SCOPE: CLINICAL DECISION SUPPORT & MONITORING PLATFORM
===================================================================================================================

[ TIER 1: SERVER MONITORING DASHBOARD (50% Milestone) ]
  Streamlit Web Application (app.py)
  - Real-time Plotly charts tracking multi-round federated training curves (Loss, Accuracy)
  - Hospital Client status matrix (Hospital 1, 2, 3 sample counts and local loss)
  - Side-by-side benchmark comparison: Centralized Baseline vs FedAvg vs FedProx
                                       │
                                       ▼
[ TIER 2: RADIOGRAPHIC EXPLAINABILITY ENGINE (75% Milestone) ]
  Grad-CAM Heatmap Generator (evaluation/grad_cam.py)
  - Ingests Akash's ViT patch attention tokens
  - Upsamples and blends colored attention heatmap over original Chest X-ray
  - Pinpoints specific lung lobes and consolidation areas for radiologist verification
                                       │
                                       ▼
[ TIER 3: HOSPITAL DECISION SUPPORT PORTAL (100% Milestone) ]
  Hospital Clinician Portal in Streamlit
  - Drag-and-drop Chest X-ray upload + clinical feature entry (Age, Sex)
  - Pneumonia prediction with exact confidence score (e.g. 84.2%)
  - Automated Specialist-Review Badge: warns doctor if prediction is borderline (40% - 60%)
  - Doctor's diagnosis notes saved directly into Aron's SQLite database (fedmed.db)
===================================================================================================================
```

---

## 2. Status at 30% Milestone (COMPLETED & VERIFIED)

You have successfully delivered the foundational evaluation and benchmarking requirements:
- [x] Pure PyTorch & NumPy clinical metrics suite in [`evaluation/metrics.py`](file:///r:/VSCODE/Main_Project/evaluation/metrics.py) calculating Accuracy, Sensitivity (Recall), Specificity, Precision, F1-Score, ROC-AUC (Mann-Whitney U), and Confusion Matrix without scikit-learn dependency.
- [x] Centralized pooled-data baseline training script [`train_centralized.py`](file:///r:/VSCODE/Main_Project/train_centralized.py) training identical `MultimodalNet` architecture.
- [x] Comparative evaluation script [`scripts/compare_models.py`](file:///r:/VSCODE/Main_Project/scripts/compare_models.py) and output log `benchmark_comparison.json`.
- [x] 4-panel comparative visualization dashboard in [`scripts/plot_graphs.py`](file:///r:/VSCODE/Main_Project/scripts/plot_graphs.py) generating `fedmed_30pct_comparison.png`.
- [x] Unified single-command test runner [`test_all_three.py`](file:///r:/VSCODE/Main_Project/test_all_three.py).

---

## 3. 50% Milestone Deliverables: Streamlit Monitoring Dashboard

### Objective
Build the foundation of the FedMed web platform: a professional **Streamlit Monitoring Dashboard** that visualizes federated training progress, connected hospital statuses, and model comparisons in an interactive browser UI.

### Key Tasks:
1. **Build `app.py` (Streamlit Platform)**:
   - Configure a clean multi-tab layout using Streamlit.
   - **Tab 1: Federated Training Progress**:
     - Read `federated_training_log.json` dynamically.
     - Plot interactive loss convergence curves (FedAvg global loss vs client local losses).
     - Plot validation accuracy curves across communication rounds using Plotly or Streamlit line charts.
   - **Tab 2: Hospital Client Status Matrix**:
     - Metric cards for Hospital 1, Hospital 2, and Hospital 3 (Sample counts, local loss, current round status).
   - **Tab 3: Benchmark Model Comparison**:
     - Display side-by-side benchmark comparison table (Centralized Baseline vs FedAvg) loaded from `benchmark_comparison.json`.
2. **Launch & Verification**:
   - Verify that running `streamlit run app.py` starts the local web server at `http://localhost:8501`.

### Code Skeleton (`app.py` - Tab 1 & Tab 2):
```python
import streamlit as st
import json, os
import pandas as pd

st.set_page_config(page_title="FedMed Platform", layout="wide", page_icon="🏥")
st.title("🏥 FedMed — Privacy-Preserving Federated Healthcare Platform")

tabs = st.tabs(["📊 Server Monitoring Dashboard", "🩺 Hospital Clinical Portal", "🗄️ Model Registry"])

with tabs[0]:
    st.header("Federated Training & Round Convergence")
    if os.path.exists("federated_training_log.json"):
        with open("federated_training_log.json") as f:
            log = json.load(f)
        col1, col2 = st.columns(2)
        col1.metric("Completed Rounds", len(log["rounds"]))
        col2.metric("Latest Global Val Accuracy", f"{log['global_val_accuracy'][-1]:.2%}")
        
        df_acc = pd.DataFrame({"Round": log["rounds"], "Accuracy": log["global_val_accuracy"]})
        st.line_chart(df_acc.set_index("Round"))
```

---

## 4. 75% Milestone Deliverables: Grad-CAM Radiographic Explainability Engine

### Objective
Provide visual explainability for clinicians by overlaying attention heatmaps onto Chest X-rays, highlighting the specific anatomical lung regions that contributed to the model's pneumonia prediction.

### Key Tasks:
1. **Implement `evaluation/grad_cam.py`**:
   - Ingest Akash's ViT $[CLS]$-to-patch attention tensor (shape `[14, 14]`).
   - Upsample the $14 \times 14$ attention map to the native image resolution ($224 \times 224$) using bicubic interpolation.
   - Normalize values to $[0, 255]$ and apply a OpenCV color colormap (`cv2.COLORMAP_JET`).
   - Blend the color heatmap with the original grayscale radiograph using `cv2.addWeighted(raw_img, 0.6, heatmap, 0.4, 0)`.
2. **Integrate into Streamlit Portal**:
   - Render side-by-side view: **Original Chest X-ray** vs. **Grad-CAM Lung Attention Overlay**.
   - Add a threshold slider allowing clinicians to adjust heatmap transparency.

---

## 5. 100% Milestone Deliverables: Hospital Decision Support Portal & Final Report

### Objective
Complete the production-grade **Hospital Decision Support UI** for clinicians, integrate patient record logging into Aron's SQLite database, and synthesize the final 4-way benchmark report.

### Key Tasks:
1. **Hospital Clinical Portal (`app.py` - Tab 2)**:
   - Provide a file uploader supporting `.png`, `.jpg`, `.jpeg`.
   - Number inputs for patient Age ($1 - 105$) and dropdown for Sex (`Male`, `Female`).
   - Call Akash's `LocalPredictor(image, age, sex)`.
   - **Diagnostic Output Card**:
     - Result banner: `PNEUMONIA DETECTED` (Red) or `NO PNEUMONIA FINDINGS` (Green).
     - Exact Confidence Score: e.g. `84.2%`.
   - **Specialist-Review Warning Badge**:
     - If prediction probability falls in the uncertain window ($0.40 \le p \le 0.60$), automatically display a prominent alert:
       `⚠️ BORDERLINE CONFIDENCE — SPECIALIST RADIOLOGIST REVIEW REQUIRED`.
   - **Doctor Notes & Audit Logging**:
     - Text area for clinician comments.
     - Save button that commits `(patient_id, age, sex, prediction, confidence, review_flag, notes)` into Aron's SQLite database (`fedmed_registry.db`).
2. **Comprehensive 4-Way Paradigm Benchmark**:
   - Synthesize the final scientific comparison table for the graduation defense:
     1. Centralized Baseline (Upper bound)
     2. Federated FedAvg on IID Data (Baseline FL)
     3. Federated FedProx on Non-IID Data (Heterogeneity-resilient FL)
     4. Federated Learning with Differential Privacy (Privacy-preserving FL)

---

## 6. Benito's Deliverables Summary Table

| Milestone | Deliverable Name | File Outputs | Verified By |
|---|---|---|---|
| **30% (Done)** | Clinical Metrics & Benchmarks | `evaluation/metrics.py`, `scripts/compare_models.py`, `test_all_three.py` | Full pipeline integration run |
| **50%** | Streamlit Monitoring Dashboard | `app.py` (Tab 1 & Tab 2) | Browser verification at `localhost:8501` |
| **75%** | Grad-CAM Explainability Engine | `evaluation/grad_cam.py` | Visual inspection of overlaid lung heatmaps |
| **100%** | Hospital Decision Support UI | Complete `app.py` with SQLite audit logging | End-to-end clinician upload & prediction test |

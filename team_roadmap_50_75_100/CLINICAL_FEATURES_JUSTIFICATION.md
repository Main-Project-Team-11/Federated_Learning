# FedMed — Clinical Feature Selection Justification (8 Parameters)

## Selected Clinical Parameters (MIMIC-IV + MIMIC-CXR)

| # | Parameter | Column Name | Category | Clinical Role in Pneumonia Detection |
|---|---|---|---|---|
| 1 | **Age** | `age` | Demographics | Baseline risk factor; older age strongly correlates with pneumonia incidence and severity. |
| 2 | **Sex** | `sex` | Demographics | Baseline physiological reference (`M` / `F` binary encoding). |
| 3 | **Oxygen Saturation (SpO₂)** | `spo2` | Respiratory | Direct indicator of hypoxemia caused by fluid/consolidation impairing alveolar gas exchange. |
| 4 | **Respiratory Rate** | `resp_rate` | Respiratory | Primary triage marker for respiratory distress (tachypnea is a core **CURB-65** pneumonia criterion). |
| 5 | **Heart Rate** | `heart_rate` | Systemic / Vital | Reflects acute infection, fever, and compensatory tachycardia from hypoxia. |
| 6 | **Temperature** | `temp_c` | Systemic / Vital | Direct marker of acute febrile or hypothermic systemic inflammatory response to infection. |
| 7 | **Systolic Blood Pressure (SBP)** | `sbp` | Hemodynamic | Key **CURB-65** severity marker detecting sepsis-induced hypotension (`SBP < 90 mmHg`). |
| 8 | **Diastolic Blood Pressure (DBP)** | `dbp` | Hemodynamic | Key **CURB-65** severity marker (`DBP <= 60 mmHg`) for hemodynamic instability. |

---

## Why Only These 8 Columns? (Viva / Review Defense Points)

1. **Aligned with Clinical Pneumonia Guidelines (CURB-65 & Triage):**
   - Rather than picking arbitrary EHR columns, these 8 features capture the core **demographic, respiratory, systemic, and hemodynamic** vitals clinicians use at the bedside to screen for and stage pneumonia.

2. **Immediate Bedside Availability (Zero Lab Turnaround Delay):**
   - Bedside vitals are recorded continuously and immediately at triage/ICU admission, whereas specialized blood labs (e.g., procalcitonin, arterial blood gas, or differential counts) often have high missingness or hours of turnaround delay.

3. **Cross-Hospital Standardization for Federated Learning:**
   - Different hospitals use different lab panels, units, and test frequencies. Standardizing on universal bedside vitals + demographics ensures consistent feature schemas across distributed hospital clients.

4. **Privacy-Utility Balance Under Differential Privacy:**
   - Keeping the tabular vector compact (8 standardized features) avoids high-dimensional sparse quasi-identifiers, reducing privacy leakage risk and noise overhead when Differential Privacy (Opacus) is enabled.

5. **Temporal Leakage Prevention (24-Hour Pre-Scan Window):**
   - All 6 vital signs are extracted strictly from `chartevents` within `[study_dt - 24h, study_dt]` (at or before the chest X-ray timestamp), guaranteeing the model never uses future post-scan measurements.

6. **Extensibility (Why Not Labs Like WBC Yet?):**
   - *Answer:* We prioritized immediate, non-invasive triage vitals available at the moment the radiograph is taken. Because `ClinicalEncoder` is a modular PyTorch MLP, additional lab markers (such as WBC or CRP) can be integrated cleanly by expanding `input_dim`.


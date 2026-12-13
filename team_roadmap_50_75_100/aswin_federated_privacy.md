# Aswin — Detailed Task Roadmap (50% → 75% → 100%)
**Roles:** Lead: Federated Learning Module (Module 3) | Lead: Privacy and Security Module (Module 4)
**Official Reference:** Section 4.8 & Table 4.2 | System Architecture: Figure 4.1

---

## 1. Master System Architecture Diagram

```mermaid
flowchart TB
    %% TIER 1: DATA
    subgraph TIER1 ["TIER 1: MULTI-SOURCE DATA PREPARATION (Aron)"]
        direction LR
        Partitions["Non-IID Dirichlet Hospital Partitions (50%)"]
    end

    %% TIER 2: CENTRAL FEDERATED SERVER (ASWIN'S PRIMARY SCOPE)
    subgraph TIER2 ["TIER 2: CENTRAL FEDERATED SERVER (Aswin's Scope)"]
        direction TB
        ClientMgr["Client Management & Dynamic Scheduling"]
        subgraph AGGREGATION ["Server Aggregation Engine"]
            direction LR
            FedAvg["FedAvg: Sample-Weighted Averaging (Done)"]
            FedProx["FedProx: Proximal Regularization (50%)"]
            SecAgg["Secure Aggregation: Mask Cancellation (100%)"]
            FedAvg --> FedProx --> SecAgg
        end
        GlobalModel["Global Model Coordinator (.pt checkpoints)"]
        ClientMgr --> AGGREGATION --> GlobalModel
    end

    %% TIER 3: LOCAL CLIENT PRIVACY ENGINE (ASWIN'S SCOPE)
    subgraph TIER3 ["TIER 3: CLIENT-SIDE PRIVACY ENGINE (Aswin's Scope)"]
        direction LR
        subgraph C1 ["Hospital Client 1"]
            direction TB
            C1_Train["Local Multimodal Training (Akash)"]
            C1_DP["Differential Privacy Engine (Opacus: 75%)\n- Gradient Clipping (Norm C)\n- Gaussian Noise Injection\n- (ε, δ) Privacy Budget Tracking"]
            C1_Train --> C1_DP
        end
        subgraph C2 ["Hospital Client 2 ... N"]
            direction TB
            C2_Train["Local Multimodal Training (Akash)"]
            C2_DP["Differential Privacy Engine (Opacus: 75%)\n- Gradient Clipping & Noise"]
            C2_Train --> C2_DP
        end
    end

    %% TIER 4: DASHBOARD
    subgraph TIER4 ["TIER 4: PLATFORM MONITORING (Benito)"]
        direction LR
        Dashboard["Streamlit Monitoring Dashboard\n- Real-time round accuracy & loss curves\n- Client training variance matrix"]
    end

    %% CLEAN UNCONGESTED FLOW
    Partitions ==>|1. Distribute Private Non-IID Data| C1_Train
    GlobalModel ==>|2. Broadcast Global Model Weights| C1_Train
    C1_DP ==>|3. Send Sanitized / DP Updates| FedAvg
    C2_DP ==>|3. Send Sanitized / DP Updates| FedAvg
    FedAvg -->|4. Stream Round Metrics & Loss Logs| Dashboard
```

```text
===================================================================================================================
                       ASWIN'S SCOPE: FEDERATED LEARNING & PRIVACY MODULES
===================================================================================================================

[ TIER 2: CENTRAL FEDERATED SERVER (Aswin) ]
  +-------------------------------------------------------------------------------------------------------------+
  |  1. FedAvg (30% Verified): Sample-weighted global averaging                                                 |
  |  2. FedProx (50% Milestone): Proximal loss regularization (mu / 2) * ||w - w^t||^2 countering client drift  |
  |  3. Secure Aggregation (100%): Pairwise cryptographic masking ensuring server cannot see raw local updates   |
  +------------------------------------------------------+------------------------------------------------------+
                                                         │ 1. Broadcast Global Model
                                                         ▼
[ TIER 3: CLIENT-SIDE PRIVACY ENGINE (Aswin - 75% Milestone) ]
  +-------------------------------------------------------------------------------------------------------------+
  |  Differential Privacy via Opacus                                                                            |
  |  - Per-sample gradient clipping with Euclidean norm threshold C = 1.0                                       |
  |  - Calibrated Gaussian noise addition: N(0, sigma^2 C^2 I)                                                  |
  |  - Privacy accountant tracking clinical privacy budget (epsilon <= 8.0, delta = 1e-5)                       |
  +------------------------------------------------------+------------------------------------------------------+
                                                         │ 2. Return Sanitized Parameter Updates
                                                         ▼
[ TIER 4: EXPERIMENT MONITORING (Benito & Aron) ]
  +-------------------------------------------------------------------------------------------------------------+
  |  Logs round accuracy, convergence trajectories, and privacy-utility tradeoff curves to Streamlit dashboard  |
  +-------------------------------------------------------------------------------------------------------------+
===================================================================================================================
```

---

## 2. Status at 30% Milestone (COMPLETED & VERIFIED)

You have successfully delivered the core federated learning baseline:
- [x] Mathematical implementation of weighted Federated Averaging: $w^{t+1} = \sum \frac{n_k}{N} w_k^{t+1}$.
- [x] Multi-round federated simulation loop in [`federated/run_simulation.py`](file:///r:/VSCODE/Main_Project/federated/run_simulation.py) orchestrating broadcast $\to$ local training $\to$ upload $\to$ FedAvg aggregation $\to$ global evaluation.
- [x] Tensor parameter movement inspector [`federated/weight_inspector.py`](file:///r:/VSCODE/Main_Project/federated/weight_inspector.py) verifying weight updates moving between clients and the central server.
- [x] Round-by-round convergence logging to `federated_training_log.json`.
- [x] Unit tests passing in [`tests/test_federated.py`](file:///r:/VSCODE/Main_Project/tests/test_federated.py) (mathematical precision and parameter dictionary alignment).

---

## 3. 50% Milestone Deliverables: FedProx Optimization for Heterogeneous Data

### Objective
Under Aron's Non-IID Dirichlet client partitions ($\alpha = 0.5$), standard FedAvg can diverge or experience client drift. You will implement the **FedProx** algorithm to stabilize federated optimization under statistical heterogeneity.

### Key Tasks:
1. **Implement Proximal Loss Regularization (`federated/fedprox.py`)**:
   - In each local client step, add the proximal penalty to the standard BCE loss:
     $$\mathcal{L}_{\text{prox}}(w; w^t) = \mathcal{L}_{\text{BCE}}(w) + \frac{\mu}{2} \sum_{i} \|w_i - w_i^t\|_2^2$$
     where $w^t$ is the frozen global model received at the beginning of the round, and $\mu$ is the proximal regularization hyperparameter (e.g., $\mu = 0.01$).
2. **Update Simulation Runner**:
   - Add parameter `--algorithm {fedavg,fedprox}` and `--mu 0.01` in `federated/run_simulation.py`.
3. **Comparative Evaluation**:
   - Run 5 rounds of **FedAvg** on Non-IID data.
   - Run 5 rounds of **FedProx** on Non-IID data.
   - Prove that FedProx reduces client parameter variance and prevents validation accuracy oscillation.

### Code Skeleton (`federated/fedprox.py`):
```python
import torch

def compute_proximal_loss(current_model, global_model, mu=0.01):
    """Computes (mu / 2) * ||w - w_t||^2 across all trainable parameters."""
    prox_loss = 0.0
    for w_curr, w_global in zip(current_model.parameters(), global_model.parameters()):
        prox_loss = prox_loss + (w_curr - w_global.detach()).pow(2).sum()
    return (mu / 2.0) * prox_loss
```

---

## 4. 75% Milestone Deliverables: Differential Privacy (DP) with Opacus

### Objective
Provide formal privacy guarantees against model inversion and membership inference attacks by integrating client-level Differential Privacy (DP) via the PyTorch **Opacus** library.

### Key Tasks:
1. **Differential Privacy Client Trainer (`training/dp_client_trainer.py`)**:
   - Integrate Opacus `PrivacyEngine`:
     - **Per-Sample Gradient Clipping:** Clip gradients to a maximum Euclidean norm $C$ (e.g., $C = 1.0$) to bound individual patient influence.
     - **Noise Addition:** Add calibrated Gaussian noise with multiplier $\sigma$ to protect gradient updates.
2. **Privacy Accounting**:
   - Compute cumulative privacy loss $(\epsilon, \delta)$ across rounds using RDP (Rényi Differential Privacy) accountant.
   - Target a clinically sound privacy budget: $\epsilon \le 8.0$ with $\delta = 10^{-5}$.
3. **Privacy-Utility Tradeoff Analysis**:
   - Log global accuracy and AUC under differing noise scales ($\sigma \in [0.5, 1.0, 1.5]$) to measure the privacy-utility tradeoff for Benito's presentation graphs.

### Code Integration Blueprint:
```python
from opacus import PrivacyEngine

def train_client_dp(model, dataloader, optimizer, epochs=2, target_epsilon=8.0, target_delta=1e-5):
    privacy_engine = PrivacyEngine()
    model, optimizer, dataloader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=dataloader,
        noise_multiplier=1.0,
        max_grad_norm=1.0,
    )
    # Standard training loop...
    eps = privacy_engine.get_epsilon(target_delta)
    print(f"Client completed training with privacy expenditure: (ε = {eps:.2f}, δ = {target_delta})")
    return model.state_dict(), eps
```

---

## 5. 100% Milestone Deliverables: Secure Aggregation Protocol

### Objective
Implement cryptographic Secure Aggregation so that the central server aggregates client parameter updates without ever having visibility into any individual hospital's raw model weights.

### Key Tasks:
1. **Implement Pairwise Zero-Sum Masking (`federated/secure_aggregation.py`)**:
   - For every pair of clients $(i, j)$, clients compute a pseudo-random shared secret to derive a mask vector $M_{i,j}$.
   - Client $i$ adds $+M_{i,j}$ while Client $j$ subtracts $-M_{i,j}$:
     $$\tilde{w}_i = w_i + \sum_{j > i} M_{i,j} - \sum_{j < i} M_{j,i}$$
2. **Server-Side Mask Cancellation**:
   - When the central server aggregates the masked client updates $\sum_{i=1}^K \tilde{w}_i$, all pairwise masks cancel out algebraically to zero:
     $$\sum_{i=1}^K \tilde{w}_i = \sum_{i=1}^K w_i$$
   - The server divides by total samples $N$ to yield the identical FedAvg global model, but zero information about individual client gradients is leaked!

---

## 6. Aswin's Deliverables Summary Table

| Milestone | Deliverable Name | File Outputs | Verified By |
|---|---|---|---|
| **30% (Done)** | FedAvg Server & Simulation | `federated/server.py`, `federated/run_simulation.py` | `tests/test_federated.py` |
| **50%** | FedProx Algorithm Engine | `federated/fedprox.py`, `--algorithm fedprox` | Non-IID variance reduction test |
| **75%** | Differential Privacy (Opacus) | `training/dp_client_trainer.py`, privacy log | $(\epsilon, \delta)$ budget calculation |
| **100%** | Secure Aggregation Protocol | `federated/secure_aggregation.py` | Mask cancellation invariant test |

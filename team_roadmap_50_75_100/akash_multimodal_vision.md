# Akash — Detailed Task Roadmap (50% → 75% → 100%)
**Roles:** Lead: Multimodal Model Module (Module 2) | Co-Lead: Local Inference & Decision Support (Module 5) & Model Registry (Module 7)
**Official Reference:** Section 4.8 & Table 4.2 | System Architecture: Figure 4.1

---

## 1. Master System Architecture Diagram

```mermaid
flowchart TB
    %% TIER 1: DATA
    subgraph TIER1 ["TIER 1: MULTI-SOURCE DATA PREPARATION (Aron)"]
        direction LR
        Partitions["Hospital Partitions (IID & Non-IID Dirichlet)"]
    end

    %% TIER 2: LOCAL MULTIMODAL MODEL (AKASH'S PRIMARY MODULE)
    subgraph TIER2 ["TIER 2: LOCAL MULTIMODAL MODEL ARCHITECTURE (Akash's Scope)"]
        direction TB
        subgraph ENCODERS ["Dual-Stream Encoders"]
            direction LR
            ViT["Image Encoder: ViT-b-16 (Done)\n- Non-overlapping patches\n- Positional embeddings\n- Visual tokens h_img"]
            ClinEnc["Clinical Pathway: MLP (Done)\n- Demographic & vitals vector\n- Clinical latent h_clin"]
        end
        subgraph FUSION ["Multimodal Fusion & Head"]
            direction LR
            Fusion["Transformer Encoder Fusion (50%)\n- Cross-modal attention\n- Fused representation"]
            ClassHead["Binary Classification Head (Done)\n- Linear projection\n- BCE logits"]
            Fusion --> ClassHead
        end
        ViT --> Fusion
        ClinEnc --> Fusion
    end

    %% TIER 3: FEDERATED SERVER
    subgraph TIER3 ["TIER 3: CENTRAL FEDERATED SERVER (Aswin)"]
        direction LR
        FedServer["Server Aggregation (FedAvg / FedProx)"]
    end

    %% TIER 4: CLINICAL INFERENCE (AKASH'S CO-LEAD MODULE)
    subgraph TIER4 ["TIER 4: LOCAL INFERENCE & DECISION SUPPORT (Benito & Akash)"]
        direction LR
        Predictor["LocalPredictor Standalone Engine (100%)\n- Packages trained global model\n- Runs single-sample inference"]
        AttentionHook["ViT Attention Token Hook (75%)\n- Extracts spatial attention weights\n- Powers Grad-CAM lung heatmap"]
        HospitalUI["Hospital Decision Support UI (Benito)"]
        Predictor --> HospitalUI
        AttentionHook --> HospitalUI
    end

    %% CLEAN UNCONGESTED FLOW
    Partitions ==>|1. Batch Tensors: Image & Clinical| ViT
    Partitions ==>|1. Batch Tensors: Image & Clinical| ClinEnc
    ClassHead <==>|2. Weight Updates & Global Broadcast| FedServer
    ClassHead -->|3. Export Trained Checkpoint| Predictor
    ViT -.->|4. Forward Attention Hook| AttentionHook
```

```text
===================================================================================================================
                       AKASH'S SCOPE: MULTIMODAL MODEL & LOCAL INFERENCE MODULES
===================================================================================================================

[ INPUT RADIOGRAPH & CLINICAL DATA ]
  Chest X-ray [B, 3, 224, 224] ──> Image Encoder (ViT-b-16 Backbone) ──> Visual Tokens h_img [B, 256]
  Clinical Tabular [B, 2]     ──> Clinical Encoder (MLP)             ──> Clinical Latent h_clin [B, 64]
                                       │
                                       ▼
[ MULTIMODAL FUSION LAYER (50% Milestone) ]
  - Dual-stream Transformer Encoder modeling inter-modal dependencies between visual & clinical tokens
  - Binary classification head mapping fused features to Pneumonia logit (BCE loss)
                                       │
                                       ▼
[ EXPLAINABILITY & INFERENCE DEPLOYMENT (75% - 100% Milestones) ]
  - ViT Attention Token Hook (75%): Extracts spatial patch attention maps for Benito's Grad-CAM heatmaps
  - Standalone LocalPredictor Engine (100%): Single-sample inference class consumed by the Streamlit Hospital UI
===================================================================================================================
```

---

## 2. Status at 30% Milestone (COMPLETED & VERIFIED)

You have successfully delivered all foundational model architecture requirements:
- [x] Vision Transformer (ViT) image encoder implemented using `torchvision.models.vit_b_16` with patch tokenization and spatial positional embeddings.
- [x] Clinical tabular encoder integrated with standardized age z-score and binary sex inputs.
- [x] Concat-and-projection `FusionClassifier` module with binary logit output for `nn.BCEWithLogitsLoss`.
- [x] End-to-end `MultimodalNet` supporting PyTorch `state_dict` parameter serialization and loading for FedAvg aggregation.
- [x] Comprehensive unit tests passing in [`tests/test_vision_and_fusion.py`](file:///r:/VSCODE/Main_Project/tests/test_vision_and_fusion.py) (forward-pass shapes, finite outputs, gradient flow, and weight round-trips).

---

## 3. 50% Milestone Deliverables: Transformer Encoder Multimodal Fusion

### Objective
Upgrade the multimodal fusion mechanism from naive concatenation to a **Transformer Encoder Fusion module** per the selected base paper (Khader et al., 2023), and benchmark lightweight ViT backbones.

### Key Tasks:
1. **Transformer Encoder Multimodal Fusion (`models/transformer_fusion.py`)**:
   - Implement cross-attention between visual token embeddings and clinical latent tokens.
   - Project visual tokens ($h_{\text{img}}$) and clinical tokens ($h_{\text{clin}}$) into a shared $d_{\text{embed}}$-dimensional space.
   - Concatenate token sequences: $Z = [h_{\text{cls}}, h_{\text{img\_tokens}}, h_{\text{clin\_tokens}}]$.
   - Apply a standard Transformer Encoder layer (Multi-Head Attention + LayerNorm + MLP) to model inter-modal dependencies before classification.
2. **Lightweight ViT Variant Benchmarking**:
   - Benchmark `vit_b_16` (86M parameters) against smaller backbones (e.g., `vit_b_32`, lightweight ViTs, or MobileNet/Tiny-ViT).
   - Evaluate memory consumption (VRAM / RAM) and local client training speed.
   - Provide a configuration parameter `vit_variant="vit_b_16"` so teammates can easily toggle variants based on available hardware.

### Code Skeleton (`models/transformer_fusion.py`):
```python
import torch
import torch.nn as nn

class TransformerFusion(nn.Module):
    def __init__(self, img_dim=256, clin_dim=64, fused_dim=256, nheads=4, num_layers=1):
        super().__init__()
        self.proj_img = nn.Linear(img_dim, fused_dim)
        self.proj_clin = nn.Linear(clin_dim, fused_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=fused_dim, nhead=nheads, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(fused_dim, 1)

    def forward(self, h_img, h_clin):
        # Shape: [B, 1, fused_dim]
        tok_img = self.proj_img(h_img).unsqueeze(1)
        tok_clin = self.proj_clin(h_clin).unsqueeze(1)
        # Token sequence: [B, 2, fused_dim]
        tokens = torch.cat([tok_img, tok_clin], dim=1)
        fused = self.transformer_encoder(tokens)
        # Pool or take pooled representation
        pooled = fused.mean(dim=1)
        return self.classifier(pooled)
```

---

## 4. 75% Milestone Deliverables: ViT Attention Token Extractor for Grad-CAM

### Objective
Expose the internal attention weights of the Vision Transformer so Benito can render radiographic heatmaps over anatomical lung structures.

### Key Tasks:
1. **Implement ViT Attention Hook (`models/vit_attention_hook.py`)**:
   - Register a forward hook on the final Multi-Head Self-Attention (MHSA) block of the Vision Transformer.
   - Capture attention matrices: shape `[B, num_heads, num_patches + 1, num_patches + 1]`.
   - Extract the $[CLS]$ token attention row with respect to the spatial patches: shape `[B, 14, 14]`.
   - Normalize spatial attention map to $[0.0, 1.0]$.
2. **Expose Attention via `MultimodalNet` Interface**:
   - Add parameter `return_attention=False` in `MultimodalNet.forward()`:
     ```python
     if return_attention:
         logits, attention_map = model(images, clinical, return_attention=True)
     ```

---

## 5. 100% Milestone Deliverables: Standalone `LocalPredictor` Engine

### Objective
Package the trained multimodal model into a standalone, single-sample inference engine directly consumable by Benito's Streamlit hospital UI.

### Key Tasks:
1. **Implement `models/local_predictor.py`**:
   - Class `LocalPredictor(checkpoint_path, device)`:
     - Automatically loads model weights from disk.
     - Sets model to `.eval()` mode with gradient calculation disabled (`torch.no_grad()`).
     - Contains method `predict(image_input, age, sex) -> dict`:
       - Accepts PIL Image, file path, or bytes.
       - Preprocesses image (resize $224 \times 224$, ImageNet normalization).
       - Preprocesses tabular data (Age z-score, Sex binary mapping).
       - Runs forward pass and applies `torch.sigmoid(logits)`.
       - Returns structured prediction dictionary:
         ```python
         {
             "prediction": "Pneumonia" if prob >= 0.5 else "Non-Pneumonia",
             "probability": float(prob),
             "specialist_review": bool(0.40 <= prob <= 0.60),
             "attention_map": np.ndarray (14x14)
         }
         ```

---

## 6. Akash's Deliverables Summary Table

| Milestone | Deliverable Name | File Outputs | Verified By |
|---|---|---|---|
| **30% (Done)** | ViT Backbone & MultimodalNet | `models/multimodal_net.py` | `tests/test_vision_and_fusion.py` |
| **50%** | Transformer Encoder Fusion | `models/transformer_fusion.py` | Unit tests & loss convergence |
| **75%** | ViT Attention Hook for Grad-CAM | `models/vit_attention_hook.py` | Attention tensor shape & non-zero test |
| **100%** | Standalone `LocalPredictor` | `models/local_predictor.py` | Integration test with Streamlit UI |

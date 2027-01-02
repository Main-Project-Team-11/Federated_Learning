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

## 3. 50% Milestone Deliverables: Transformer Encoder Multimodal Fusion (**COMPLETED**)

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

## 4. 75% Milestone Deliverables: ViT Attention Extraction & Lightweight ViT Benchmarking (**COMPLETED — full-data benchmark pending**)

### 4.1 Objectives
1. Expose final-layer Vision Transformer `[CLS]`-to-patch self-attention maps so Benito can build visual explanation overlays over Chest X-rays without changing `state_dict` keys or breaking training.
2. Add lightweight, zero-dependency ViT variants (`vit_s_16`, `vit_t_16`) alongside existing `torchvision` variants (`vit_b_16`, `vit_b_32`, etc.).
3. Quantify parameter footprint, compute latency, peak CUDA memory, theoretical FL communication overhead, and preliminary diagnostic feasibility across `vit_b_16`, `vit_b_32`, `vit_s_16`, and `vit_t_16`.

### 4.2 Implemented Features & Architecture Overview
* **Attention extraction utility:** [`models/vit_attention_hook.py`](../models/vit_attention_hook.py) (`VitAttentionHook`, `normalize_cls_attention`) — plain Python class (not an `nn.Module`), adding zero trainable parameters or persistent buffers.
* **Model integration:** [`models/multimodal_net.py`](../models/multimodal_net.py) — optional `return_attention: bool = False` on `ImageEncoder.forward` and `MultimodalNet.forward`, plus `LIGHTWEIGHT_VIT_CONFIGS` (`vit_s_16`, `vit_t_16`).
* **Package exports:** [`models/__init__.py`](../models/__init__.py) exports `LIGHTWEIGHT_VIT_CONFIGS`, `ImageEncoder`, `FusionClassifier`, `TransformerFusion`, `MultimodalNet`, and `VitAttentionHook`.
* **Benchmarking suite:** [`scripts/benchmark_vit_variants.py`](../scripts/benchmark_vit_variants.py) — `efficiency`, `pilot`, and `full` modes. Detailed measurements are tracked in [`akash_vit_benchmark_report.md`](akash_vit_benchmark_report.md).
* **Preserved defaults:** `vit_b_16` remains the default backbone; `TransformerFusion` (50%), `FusionClassifier` (30%), and `ClinicalEncoder` remain unmodified.

### 4.3 Vision Transformer Configurations

| Variant | Source | `image_size` | `patch_size` | Layers | Heads | `hidden_dim` | `mlp_dim` | FedMed Total Params | Pretrained |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `vit_b_16` *(default)* | `torchvision.models` | 224 | 16 | 12 | 12 | 768 | 3072 | 86,608,289 | Yes (`torchvision`) |
| `vit_b_32` | `torchvision.models` | 224 | 32 | 12 | 12 | 768 | 3072 | 88,264,865 | Yes (`torchvision`) |
| `vit_s_16` | `LIGHTWEIGHT_VIT_CONFIGS` | 224 | 16 | 12 | 6 | 384 | 1536 | 22,376,993 (`-74.16%`) | No (random init + warning) |
| `vit_t_16` | `LIGHTWEIGHT_VIT_CONFIGS` | 224 | 16 | 12 | 3 | 192 | 768 | 6,186,593 (`-92.86%`) | No (random init + warning) |

### 4.4 Attention Extraction Mechanism
* **Why a standard hook alone fails:** In `torchvision` (`0.25.0+cu130`), `EncoderBlock.forward` hardcodes `self.self_attention(x, x, x, need_weights=False)`, so a plain forward hook receives `attn_weights = None`.
* **Scoped pre-hook + forward hook:** `VitAttentionHook.capture()` registers:
  1. A forward pre-hook (`with_kwargs=True`) on `encoder.layers[layer_index].self_attention` (default `layer_index=-1`) that overrides `need_weights=True` and `average_attn_weights=False` when not passed positionally.
  2. A forward hook that immediately `.detach()`es and captures the 4D per-head attention tensor `[B, num_heads, seq_len, seq_len]`.
  * Both temporary hooks are removed in `finally` (including on exceptions). On exception, `_raw_attention` is cleared; `ImageEncoder.forward` also calls `hook.clear()` in an outer `finally` to prevent stale tensors or retained graphs.
  * When `return_attention=False` (default), no hooks attach and PyTorch retains its standard fast SDPA path.
* **CLS-to-patch extraction & dynamic patch grid (`normalize_cls_attention`):**
  * Slices `attention_weights[:, :, 0, 1:]`, casts to `float32`, averages across heads (`dim=1`), and reshapes dynamically to `[B, grid_height, grid_width]` derived from `vit.image_size // vit.patch_size` (`14×14` for `patch_size=16`, `7×7` for `patch_size=32`).
  * Applies per-sample min-max normalization into `[0.0, 1.0]` with `eps=1e-8`; uniform/near-uniform samples safely map to exact zeros (`0.0`) with no division by zero, `NaN`, or `Inf`.

> **Important interpretation note:** The returned tensor is a **final-layer CLS-to-patch self-attention visualization**. It is **not** gradient-based Grad-CAM and is **not** a clinically validated lesion localization map.

### 4.5 Public Model API & Tensor Shapes
* `ImageEncoder.forward(x, return_attention=False)`:
  * `False` $\rightarrow$ `h_img [B, 256]` (`float32`, configurable `embed_dim`).
  * `True` $\rightarrow$ `(h_img [B, 256], attention_map [B, H_p, W_p])`.
* `MultimodalNet.forward(images, clinical_features, return_attention=False)`:
  * Inputs: `images [B, 3, 224, 224]` (`float32`), `clinical_features [B, 2]` (NIH/CheXpert) or `[B, 8]` (MIMIC) (`float32`).
  * `False` $\rightarrow$ `logits [B, 1]` (`float32`, unnormalized).
  * `True` $\rightarrow$ `(logits [B, 1], attention_map [B, H_p, W_p])` (`float32`, detached, `[0.0, 1.0]`, same device as input).
* Spatial attention grid: `vit_b_16` / `vit_s_16` / `vit_t_16` $\rightarrow$ `[B, 14, 14]`; `vit_b_32` $\rightarrow$ `[B, 7, 7]`.
* Raw per-head attention (via `VitAttentionHook.get_raw_attention()`): `vit_b_16` `[B, 12, 197, 197]`, `vit_b_32` `[B, 12, 50, 50]`, `vit_s_16` `[B, 6, 197, 197]`, `vit_t_16` `[B, 3, 197, 197]`.
* Calling `forward(..., return_attention=True)` does **not** silently alter `model.training`.

### 4.6 Pretrained Weight Limitations & Checkpoint Compatibility
* `vit_s_16` and `vit_t_16` do **not** have `torchvision` pretrained weights. Requesting `pretrained=True` emits an explicit `UserWarning` + console log and falls back to random initialization (`encoder.pretrained_requested=True`, `encoder.is_pretrained=False`).
* Existing `vit_b_16` checkpoints (`best_global_model.pt`, `checkpoints/global_model_init.pt`, 181 keys) pass `models.model_registry.validate_checkpoint_state_dict` and `load_state_dict(..., strict=True)` (`missing=0, unexpected=0`).
* Same-architecture round-trip saves/reloads pass for all 4 variants. Cross-backbone loads are rejected with `ValueError` by `models/model_registry.py`.

### 4.7 Teammate Integration Handover

#### For Aswin (FL, FedProx & Opacus DP)
* Default `model(images, clinical)` returns `logits [B, 1]` unchanged.
* Construct any variant via `MultimodalNet(num_clinical_features=8, vit_variant="vit_s_16", pretrained=False)` or pass `--vit-variant {vit_b_16,vit_b_32,vit_s_16,vit_t_16}` to `federated/run_simulation.py`.
* Only aggregate or reload checkpoints from identical `vit_variant` architectures.
* Use **`pos_weight_val=2.062762`** for MIMIC Stage 9 (do **not** reuse NIH/CheXpert's `18.60`).
* **Known issues requiring coordination before/during DP & FL updates:**
  1. `ClinicalEncoder` uses `nn.BatchNorm1d(32)` and legacy `FusionClassifier` uses `nn.BatchNorm1d(128)` (`VisionTransformer` and `TransformerFusion` use `LayerNorm`). Opacus `ModuleValidator` requires replacing `BatchNorm1d` (e.g., `GroupNorm`/`LayerNorm`), which will break strict `state_dict` compatibility with existing non-DP checkpoints if changed without versioning.
  2. `federated/run_simulation.py` logs the *requested* `pretrained` flag in `sim_config`, not `global_model.image_encoder.is_pretrained`.
  3. `max_batches` in `run_simulation.py` truncates both training and per-round validation.
  4. `evaluation/metrics.py:evaluate_clinical_metrics` returns `0.0` (or `NaN` from `sklearn`) instead of `None` on single-class subsets.
  5. Global PyTorch RNG consumption during model initialization causes `DataLoader(shuffle=True)` batch order to differ across variants when `max_batches` is set; consider passing an explicit `torch.Generator` per DataLoader for strictly paired subsampled comparisons.

#### For Benito (75% Explainability & 100% Clinical Portal)
```python
model.eval()

with torch.no_grad():
    logits, attention_map = model(
        images,
        clinical,
        return_attention=True,
    )

probability = torch.sigmoid(logits)     # [B, 1], float32 in [0.0, 1.0]
heatmap = attention_map[0].cpu().numpy()  # [H_p, W_p], float32 in [0.0, 1.0]
```
* **Dimensions:** `[14, 14]` for `vit_b_16`, `vit_s_16`, `vit_t_16`; `[7, 7]` for `vit_b_32`. Upsample dynamically to `(224, 224)` without hardcoding `14`.
* **Normalization & edge cases:** Independently normalized per sample to `[0.0, 1.0]`; uniform maps safely return all zeros (`0.0`).
* **Device & safety:** Returned on the model/input device, detached (`requires_grad=False`), finite `float32`; call `.cpu().numpy()` before OpenCV/Matplotlib.
* **Concurrency:** `VitAttentionHook.capture()` is non-reentrant and temporarily attaches hooks to `self_attention`; synchronize externally if multiple threads invoke the same `model` instance concurrently.
* **Interpretation:** Final-layer CLS-to-patch self-attention visualization — **not** gradient-based Grad-CAM or clinically validated lesion localization.

### 4.8 Testing & Verification Results (Phase 5)
* **Compile checks (`python -m py_compile` on all 7 modified/new files):** `7/7 passed` (`exit=0`).
* **Targeted regression suite (`tests/test_vit_attention.py`, `test_lightweight_vit.py`, `test_benchmark_vit.py`, `test_vision_and_fusion.py`, `test_federated.py`, `test_aron_50_75.py`):** **`39/39 passed`** (`53.287s`).
* **Full discovery (`python -m unittest discover -s tests -v`):** **`44/45 passed`** (`55.476s`); 1 pre-existing environmental error (`test_model_registry.TestModelRegistryRollback.test_stage10_audit_trail_with_mimic_report`) due to missing gitignored `data_prep/` NIH/CheXpert reports.
* **CPU/CUDA Benito explainability contract:** All 4 variants (`vit_b_16`, `vit_b_32`, `vit_s_16`, `vit_t_16`) + configurable `embed_dims` passed.
* **Checkpoint compatibility:** `best_global_model.pt` and `checkpoints/global_model_init.pt` strict load passed (`missing=0, unexpected=0, keys=181`); same-architecture round trips passed for all 4 variants.

### 4.9 Known Limitations
* No `torchvision` pretrained weights for `vit_s_16` / `vit_t_16`.
* Full-data diagnostic benchmarking (`--mode full`) is **pending**.
* Global RNG consumption shifts pilot `max_batches` subsets across variants (documented in [`akash_vit_benchmark_report.md`](akash_vit_benchmark_report.md)).
* Non-reentrant scoped hooks require locking for concurrent multi-threaded inference on one model instance.
* `ClinicalEncoder`'s `BatchNorm1d` requires `batch_size >= 2` in `.train()` mode and Opacus replacement before DP training.

---

## 5. 100% Milestone Deliverables: Standalone `LocalPredictor` Engine (**PENDING**)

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

| Milestone | Deliverable Name | File Outputs | Verified By | Status |
|---|---|---|---|---|
|---|---|---|---|
| **30% (Done)** | ViT Backbone & MultimodalNet | `models/multimodal_net.py` | `tests/test_vision_and_fusion.py` | **COMPLETED** |
| **50% (Done)** | Transformer Encoder Fusion | `models/transformer_fusion.py` | `tests/test_vision_and_fusion.py` | **COMPLETED** |
| **75% (Done)** | ViT Attention Hook & Lightweight ViTs | `models/vit_attention_hook.py`, `models/multimodal_net.py` (`vit_s_16`, `vit_t_16`), `scripts/benchmark_vit_variants.py` | `tests/test_vit_attention.py`, `tests/test_lightweight_vit.py`, `tests/test_benchmark_vit.py` (39/39 targeted) | **COMPLETED** |
| **75% (Eval)** | Efficiency & Pilot ViT Benchmarks | `akash_vit_benchmark_report.md`, `benchmark_results/vit_75pct/*.json` | CUDA RTX 2050 runs (`efficiency`, `pilot`) | **COMPLETED (pilot preliminary; full-data PENDING)** |
| **100%** | Standalone `LocalPredictor` | `models/local_predictor.py` | Integration test with Streamlit UI | **PENDING** |

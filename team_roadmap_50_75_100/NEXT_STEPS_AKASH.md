# Next Steps for Akash (75% Validation & 100% Milestone)

> [!IMPORTANT]
> ### Mandatory First Step: Read Context & Teammate Docs Before Coding
> Before writing any code, **do not guess interfaces or tensor shapes**. Read:
> 1. Root [`README.md`](../README.md) — project overview, current status, and batch contract (`[B, 2]` for NIH/CheXpert, `[B, 8]` for MIMIC).
> 2. [`data/README.md`](../data/README.md) & [`data/multimodal_dataset.py`](../data/multimodal_dataset.py) — how `FEDMED_DATA_DIR`, `FEDMED_IMAGE_ROOT`, `non_iid=True`, and 8-feature clinical vectors work.
> 3. [`README_ROADMAP_OVERVIEW.md`](README_ROADMAP_OVERVIEW.md) — overall 50%/75%/100% architecture.
> 4. **Your specs & benchmark report:**
>    - Technical spec: [`akash_multimodal_vision.md`](akash_multimodal_vision.md)
>    - Benchmark report: [`akash_vit_benchmark_report.md`](akash_vit_benchmark_report.md)
>    - Teammate docs: [`aron_data_and_registry.md`](aron_data_and_registry.md), [`aswin_federated_privacy.md`](aswin_federated_privacy.md), [`benito_inference_ui_eval.md`](benito_inference_ui_eval.md)

---

## Completed on `feature/akash-75pct`
- **50% Transformer Encoder Fusion:** [`models/transformer_fusion.py`](../models/transformer_fusion.py) (`fusion_type="transformer"` default in `MultimodalNet`, verified for 2-dim and 8-dim clinical inputs).
- **75% ViT Attention Extraction:** [`models/vit_attention_hook.py`](../models/vit_attention_hook.py) (`VitAttentionHook`, `normalize_cls_attention`) + optional `return_attention=True` on `ImageEncoder` and `MultimodalNet` (zero `state_dict` changes).
- **75% Lightweight ViT Variants:** `vit_s_16` (`-74.16%` params) and `vit_t_16` (`-92.86%` params) via `torchvision` `VisionTransformer` (`LIGHTWEIGHT_VIT_CONFIGS`), keeping `vit_b_16` as default.
- **75% Efficiency & Pilot Benchmarks:** [`scripts/benchmark_vit_variants.py`](../scripts/benchmark_vit_variants.py) + tracked summaries in [`benchmark_results/vit_75pct/`](benchmark_results/vit_75pct) and [`akash_vit_benchmark_report.md`](akash_vit_benchmark_report.md).
- **Integration & Regression Verification:** `39/39` targeted tests passing (`tests/test_vit_attention.py`, `test_lightweight_vit.py`, `test_benchmark_vit.py`, `test_vision_and_fusion.py`, `test_federated.py`, `test_aron_50_75.py`); `44/45` full discovery (`test_stage10_audit_trail_with_mimic_report` fails solely due to absent gitignored `data_prep/`).

---

## Remaining Work

### 1. 75% Validation Follow-Up — Full-Data Diagnostic Benchmark (**PENDING**)
- Execute `--mode full` for `vit_b_16`, `vit_b_32`, `vit_s_16`, and `vit_t_16` on local GPU (one variant at a time) or Google Colab using the commands in [`akash_vit_benchmark_report.md`](akash_vit_benchmark_report.md).
- Keep `vit_b_16` as the default backbone until full-data diagnostic trade-offs are measured.

### 2. 100% Milestone — Standalone `LocalPredictor` Engine (**PENDING**)
- Implement `models/local_predictor.py` packaging a trained checkpoint + preprocessing + `return_attention=True` output for Benito's Hospital Clinical Portal (`app.py`).
- Coordinate with **Aswin** on `BatchNorm1d` replacement for Opacus DP and `DataLoader(generator=...)` seeding before any cross-variant DP ablations.
- Coordinate with **Benito** to consume `logits, attention_map = model(images, clinical, return_attention=True)` in `evaluation/grad_cam.py`.


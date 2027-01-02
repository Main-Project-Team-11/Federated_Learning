"""
models/__init__.py
FedMed Model Package.

Exports the core multimodal architecture components for federated pneumonia detection:
  - ImageEncoder: Vision Transformer (ViT) image backbone.
  - LIGHTWEIGHT_VIT_CONFIGS: Config registry for custom vit_s_16 and vit_t_16 variants.
  - FusionClassifier: Multimodal fusion and binary classification head.
  - TransformerFusion: Transformer Encoder multimodal fusion head.
  - MultimodalNet: Assembled multimodal model combining vision and clinical pathways.
  - VitAttentionHook: Scoped ViT CLS-to-patch attention extraction utility.
"""
from models.multimodal_net import (
    LIGHTWEIGHT_VIT_CONFIGS,
    ImageEncoder,
    FusionClassifier,
    MultimodalNet,
)
from models.transformer_fusion import TransformerFusion
from models.vit_attention_hook import VitAttentionHook

__all__ = [
    "LIGHTWEIGHT_VIT_CONFIGS",
    "ImageEncoder",
    "FusionClassifier",
    "TransformerFusion",
    "MultimodalNet",
    "VitAttentionHook",
]

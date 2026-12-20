"""
tests/test_vision_and_fusion.py
Member 2 Unit Tests — Vision Encoder, Transformer Fusion & MultimodalNet.

Verifies:
  1. ImageEncoder forward pass shapes, dtypes, and numerical health.
  2. Legacy FusionClassifier forward pass shapes and finite outputs.
  3. TransformerFusion forward pass (multi-layer, multi-head, batch size 1 & >1).
  4. MultimodalNet end-to-end forward pass for NIH/CheXpert (num_clinical_features=2)
     and MIMIC (num_clinical_features=8), including batch size 1 inference.
  5. Backpropagation and gradient flow reaching image_encoder, clinical_encoder,
     and TransformerFusion parameters.
  6. state_dict serialization and load_state_dict round-trip (FedAvg readiness).

All tests use synthetic tensors — no real dataset or pretrained weight download
is required.
"""
import os
import sys
import tempfile
import unittest
import torch
import torch.nn as nn

# Ensure workspace root is in Python path (matches project convention)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.clinical_encoder import ClinicalEncoder
from models.multimodal_net import ImageEncoder, FusionClassifier, MultimodalNet
from models.transformer_fusion import TransformerFusion


def test_vit_image_encoder() -> None:
    """Verify ViT ImageEncoder produces correct shape/dtype with no NaN/Inf."""
    encoder = ImageEncoder(embed_dim=256, vit_variant="vit_b_16", pretrained=False)
    dummy_images = torch.randn(2, 3, 224, 224)

    h_img = encoder(dummy_images)

    assert h_img.shape == (2, 256), f"Expected shape (2, 256), got {h_img.shape}"
    assert h_img.dtype == torch.float32, f"Expected dtype float32, got {h_img.dtype}"
    assert not torch.isnan(h_img).any(), "NaN detected in ImageEncoder output"
    assert not torch.isinf(h_img).any(), "Inf detected in ImageEncoder output"

    print("[PASS] Test 1 — ViT ImageEncoder forward pass verified.")


def test_fusion_classifier() -> None:
    """Verify legacy FusionClassifier produces [B, 1] logits with finite values."""
    fusion = FusionClassifier(
        img_embed_dim=256, clin_embed_dim=64, hidden_dim=128, dropout_rate=0.3
    )
    fusion.eval()

    h_img = torch.randn(4, 256)
    h_clin = torch.randn(4, 64)

    logits = fusion(h_img, h_clin)

    assert logits.shape == (4, 1), f"Expected shape (4, 1), got {logits.shape}"
    assert torch.isfinite(logits).all(), "Non-finite values detected in FusionClassifier output"

    print("[PASS] Test 2 — Legacy FusionClassifier forward pass verified.")


def test_transformer_fusion() -> None:
    """Verify TransformerFusion produces [B, 1] logits across batch sizes including B=1."""
    fusion = TransformerFusion(
        img_dim=256,
        clin_dim=64,
        fused_dim=128,
        nheads=4,
        num_layers=2,
        dropout=0.1,
    )

    # Batch size 1 in train mode (LayerNorm supports B=1)
    fusion.train()
    logits_b1 = fusion(torch.randn(1, 256), torch.randn(1, 64))
    assert logits_b1.shape == (1, 1), f"Expected shape (1, 1), got {logits_b1.shape}"
    assert torch.isfinite(logits_b1).all(), "Non-finite values for B=1"

    # Batch size 4 in eval mode
    fusion.eval()
    logits_b4 = fusion(torch.randn(4, 256), torch.randn(4, 64))
    assert logits_b4.shape == (4, 1), f"Expected shape (4, 1), got {logits_b4.shape}"
    assert torch.isfinite(logits_b4).all(), "Non-finite values for B=4"

    print("[PASS] Test 3 — TransformerFusion forward pass verified (B=1 and B=4).")


def test_multimodal_net_forward() -> None:
    """Verify MultimodalNet with TransformerFusion for both 2-feature and 8-feature configs."""
    for num_features in (2, 8):
        clinical_enc = ClinicalEncoder(input_dim=num_features, hidden_dim=32, output_dim=64)
        model = MultimodalNet(
            clinical_encoder_module=clinical_enc,
            img_embed_dim=256,
            clin_embed_dim=64,
            num_clinical_features=num_features,
            vit_variant="vit_b_16",
            pretrained=False,
        )
        assert isinstance(model.fusion_classifier, TransformerFusion)
        model.eval()

        # Batch size 2 and batch size 1
        for batch_size in (2, 1):
            dummy_images = torch.randn(batch_size, 3, 224, 224)
            dummy_clinical = torch.randn(batch_size, num_features)
            logits = model(dummy_images, dummy_clinical)

            assert logits.shape == (batch_size, 1), (
                f"Expected shape ({batch_size}, 1) for num_features={num_features}, got {logits.shape}"
            )
            assert torch.isfinite(logits).all(), (
                f"Non-finite values detected for num_features={num_features}, B={batch_size}"
            )

    print("[PASS] Test 4 — MultimodalNet forward pass verified for 2-feature and 8-feature configs (B=1, B=2).")


def test_backward_pass() -> None:
    """Verify loss.backward() propagates gradients to image, clinical, and TransformerFusion params."""
    for num_features in (2, 8):
        model = MultimodalNet(
            clinical_encoder_module=None,
            img_embed_dim=256,
            clin_embed_dim=64,
            num_clinical_features=num_features,
            vit_variant="vit_b_16",
            pretrained=False,
        )
        model.train()

        dummy_images = torch.randn(2, 3, 224, 224)
        dummy_clinical = torch.randn(2, num_features)
        dummy_labels = torch.tensor([[1.0], [0.0]])

        criterion = nn.BCEWithLogitsLoss()
        logits = model(dummy_images, dummy_clinical)
        loss = criterion(logits, dummy_labels)
        loss.backward()

        img_grads = sum(
            1 for p in model.image_encoder.parameters()
            if p.grad is not None and p.grad.abs().sum() > 0
        )
        clin_grads = sum(
            1 for p in model.clinical_encoder.parameters()
            if p.grad is not None and p.grad.abs().sum() > 0
        )
        fusion_grads = sum(
            1 for p in model.fusion_classifier.parameters()
            if p.grad is not None and p.grad.abs().sum() > 0
        )

        assert img_grads > 0, f"No gradients in image_encoder (num_features={num_features})"
        assert clin_grads > 0, f"No gradients in clinical_encoder (num_features={num_features})"
        assert fusion_grads > 0, f"No gradients in TransformerFusion (num_features={num_features})"

    print("[PASS] Test 5 — Backpropagation verified across image, clinical, and TransformerFusion modules.")


def test_state_dict_round_trip() -> None:
    """Verify state_dict save/load round-trip (in-memory & disk) for 2-feature and 8-feature configs."""
    for num_features in (2, 8):
        model1 = MultimodalNet(
            clinical_encoder_module=None,
            img_embed_dim=256,
            clin_embed_dim=64,
            num_clinical_features=num_features,
            vit_variant="vit_b_16",
            pretrained=False,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, f"model_{num_features}.pt")
            torch.save(model1.state_dict(), ckpt_path)

            model2 = MultimodalNet(
                clinical_encoder_module=None,
                img_embed_dim=256,
                clin_embed_dim=64,
                num_clinical_features=num_features,
                vit_variant="vit_b_16",
                pretrained=False,
            )
            load_result = model2.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
            assert len(load_result.missing_keys) == 0, f"Missing keys: {load_result.missing_keys}"
            assert len(load_result.unexpected_keys) == 0, f"Unexpected keys: {load_result.unexpected_keys}"

            dummy_images = torch.randn(2, 3, 224, 224)
            dummy_clinical = torch.randn(2, num_features)
            model1.eval()
            model2.eval()
            with torch.no_grad():
                out1 = model1(dummy_images, dummy_clinical)
                out2 = model2(dummy_images, dummy_clinical)
            assert torch.equal(out1, out2), f"Outputs differ after round-trip for num_features={num_features}"

    print("[PASS] Test 6 — state_dict disk save/load round-trip verified for 2-feature and 8-feature configs.")


class TestVisionAndFusion(unittest.TestCase):
    """Unittest discovery wrapper for vision and Transformer fusion tests."""

    def test_vit_image_encoder(self) -> None:
        test_vit_image_encoder()

    def test_fusion_classifier(self) -> None:
        test_fusion_classifier()

    def test_transformer_fusion(self) -> None:
        test_transformer_fusion()

    def test_multimodal_net_forward(self) -> None:
        test_multimodal_net_forward()

    def test_backward_pass(self) -> None:
        test_backward_pass()

    def test_state_dict_round_trip(self) -> None:
        test_state_dict_round_trip()


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""
tests/test_lightweight_vit.py
Unit & integration tests for Akash's 75% Milestone (Phase 3):
  - Lightweight torchvision VisionTransformer variants: vit_s_16 and vit_t_16
  - Pretrained fallback warnings and actual initialization metadata
  - Attention extraction compatibility (spatial & raw per-head shapes)
  - 2-dim / 8-dim clinical inputs, TransformerFusion & concat fusion
  - FedAvg / FedProx compatibility and registry mismatch rejection
  - Preservation of vit_b_16 checkpoints and invalid variant rejection

All tests use pretrained=False (except warning check, which never downloads)
and release models sequentially to keep memory usage low.
"""
import copy
import gc
import os
import sys
import tempfile
import unittest
import warnings

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from federated.fedprox import compute_proximal_loss, snapshot_global_parameters
from federated.server import aggregate_updates
from models import (
    FusionClassifier,
    ImageEncoder,
    LIGHTWEIGHT_VIT_CONFIGS,
    MultimodalNet,
    TransformerFusion,
    VitAttentionHook,
)
from models.model_registry import extract_state_dict, validate_checkpoint_state_dict
from training.client_trainer import train_client_local


def _release(*objs) -> None:
    for obj in objs:
        del obj
    gc.collect()


def _hook_counts(module: nn.Module) -> tuple[int, int]:
    return len(module._forward_pre_hooks), len(module._forward_hooks)


class TestLightweightViTVariants(unittest.TestCase):
    """Covers Phase 3 requirements 1–16."""

    def test_01_variant_configs_and_architecture_specs(self) -> None:
        """Tests 1 & 2: construction, hidden_dim, mlp_dim, layers, heads, patch_size."""
        expected = {
            "vit_s_16": {
                "image_size": 224,
                "patch_size": 16,
                "num_layers": 12,
                "num_heads": 6,
                "hidden_dim": 384,
                "mlp_dim": 1536,
            },
            "vit_t_16": {
                "image_size": 224,
                "patch_size": 16,
                "num_layers": 12,
                "num_heads": 3,
                "hidden_dim": 192,
                "mlp_dim": 768,
            },
        }
        self.assertEqual(set(LIGHTWEIGHT_VIT_CONFIGS.keys()), {"vit_s_16", "vit_t_16"})

        for variant, spec in expected.items():
            encoder = ImageEncoder(embed_dim=256, vit_variant=variant, pretrained=False)
            vit = encoder.vit

            self.assertEqual(encoder.vit_variant, variant)
            self.assertFalse(encoder.pretrained_requested)
            self.assertFalse(encoder.is_pretrained)
            self.assertEqual(vit.image_size, spec["image_size"])
            self.assertEqual(vit.patch_size, spec["patch_size"])
            self.assertEqual(vit.hidden_dim, spec["hidden_dim"])
            self.assertEqual(vit.mlp_dim, spec["mlp_dim"])
            self.assertEqual(len(vit.encoder.layers), spec["num_layers"])
            self.assertEqual(vit.encoder.layers[0].num_heads, spec["num_heads"])
            self.assertEqual(vit.heads.head.in_features, spec["hidden_dim"])
            self.assertEqual(vit.heads.head.out_features, 256)
            _release(encoder)

    def test_02_forward_shapes_clinical_dims_and_fusion_types(self) -> None:
        """Tests 3, 4, 5, 6: [B, 256] image emb, [B, 1] logits, 2/8 clinical, transformer/concat."""
        images = torch.randn(2, 3, 224, 224)

        for variant in ("vit_s_16", "vit_t_16"):
            for fusion_type in ("transformer", "concat"):
                for num_features in (2, 8):
                    model = MultimodalNet(
                        num_clinical_features=num_features,
                        vit_variant=variant,
                        pretrained=False,
                        fusion_type=fusion_type,
                    )
                    model.eval()
                    expected_fusion = (
                        TransformerFusion if fusion_type == "transformer" else FusionClassifier
                    )
                    self.assertIsInstance(model.fusion_classifier, expected_fusion)

                    clinical = torch.randn(2, num_features)
                    with torch.no_grad():
                        h_img = model.image_encoder(images)
                        logits = model(images, clinical)

                    self.assertEqual(h_img.shape, (2, 256))
                    self.assertEqual(logits.shape, (2, 1))
                    self.assertEqual(logits.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(logits).all())
                    _release(model)

    def test_03_attention_extraction_spatial_and_raw_shapes(self) -> None:
        """Tests 7, 8, 9, 15: [B, 14, 14] spatial, [B, H, 197, 197] raw, finite, [0, 1], detached."""
        expected_heads = {"vit_s_16": 6, "vit_t_16": 3}
        images = torch.randn(2, 3, 224, 224)
        clinical = torch.randn(2, 8)

        for variant, num_heads in expected_heads.items():
            torch.manual_seed(21 + num_heads)
            model = MultimodalNet(
                num_clinical_features=8,
                vit_variant=variant,
                pretrained=False,
                fusion_type="transformer",
            )
            model.eval()

            with torch.no_grad():
                default_logits = model(images, clinical)
                logits, attn_map = model(images, clinical, return_attention=True)

            self.assertEqual(logits.shape, (2, 1))
            self.assertEqual(attn_map.shape, (2, 14, 14))
            self.assertEqual(attn_map.dtype, torch.float32)
            self.assertFalse(attn_map.requires_grad)
            self.assertTrue(torch.isfinite(attn_map).all())
            self.assertGreaterEqual(attn_map.min().item(), 0.0)
            self.assertLessEqual(attn_map.max().item(), 1.0)
            self.assertEqual(attn_map.device, images.device)
            self.assertTrue(torch.allclose(default_logits, logits, atol=1e-4, rtol=1e-4))

            # Verify raw 4D per-head attention shape
            hook = VitAttentionHook(model.image_encoder.vit, layer_index=-1)
            with torch.no_grad():
                with hook.capture():
                    _ = model.image_encoder.vit(images)
                    raw = hook.get_raw_attention()
            hook.clear()
            self.assertEqual(raw.shape, (2, num_heads, 197, 197))
            self.assertFalse(raw.requires_grad)

            target_attn = model.image_encoder.vit.encoder.layers[-1].self_attention
            self.assertEqual(_hook_counts(target_attn), (0, 0))
            _release(model)

    def test_04_backward_checkpoint_fedavg_and_fedprox(self) -> None:
        """Tests 10, 11, 12: backward, weighted BCE, FedAvg, FedProx, checkpoint round-trip."""
        images = torch.randn(2, 3, 224, 224)
        clinical = torch.randn(2, 8)
        labels = torch.tensor([[1.0], [0.0]])
        mock_loader = [{"image": images, "clinical": clinical, "label": labels}]

        for variant in ("vit_s_16", "vit_t_16"):
            model = MultimodalNet(
                num_clinical_features=8,
                vit_variant=variant,
                pretrained=False,
                fusion_type="transformer",
            )
            model.train()

            # Weighted BCEWithLogitsLoss + backward pass
            criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([18.60]))
            model.zero_grad(set_to_none=True)
            logits = model(images, clinical)
            loss = criterion(logits, labels)
            loss.backward()

            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.image_encoder.parameters())
            )
            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.clinical_encoder.parameters())
            )
            self.assertTrue(
                any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.fusion_classifier.parameters())
            )

            # FedProx proximal loss & FedAvg aggregation between same-backbone clients
            global_snapshot = snapshot_global_parameters(model)
            sd1, losses1 = train_client_local(
                copy.deepcopy(model),
                mock_loader,
                epochs=1,
                lr=1e-4,
                device="cpu",
                global_params=global_snapshot,
                mu=0.01,
            )
            sd2, _ = train_client_local(
                copy.deepcopy(model),
                mock_loader,
                epochs=1,
                lr=1e-4,
                device="cpu",
                global_params=global_snapshot,
                mu=0.01,
            )
            self.assertEqual(len(losses1), 1)
            self.assertGreater(losses1[0], 0.0)

            prox_val = compute_proximal_loss(model, global_snapshot, mu=0.01)
            self.assertEqual(prox_val.item(), 0.0)

            agg = aggregate_updates([sd1, sd2], [100, 200], algorithm="fedprox")

            with tempfile.TemporaryDirectory() as tmpdir:
                ckpt_path = os.path.join(tmpdir, f"{variant}.pt")
                torch.save(agg, ckpt_path)

                reloaded = MultimodalNet(
                    num_clinical_features=8,
                    vit_variant=variant,
                    pretrained=False,
                    fusion_type="transformer",
                )
                loaded_sd = extract_state_dict(
                    torch.load(ckpt_path, map_location="cpu", weights_only=True)
                )
                validate_checkpoint_state_dict(loaded_sd, reloaded)
                load_res = reloaded.load_state_dict(loaded_sd, strict=True)
                self.assertEqual(load_res.missing_keys, [])
                self.assertEqual(load_res.unexpected_keys, [])
                _release(reloaded)

            _release(model, sd1, sd2, agg, global_snapshot)

    def test_05_pretrained_fallback_warning(self) -> None:
        """Test 13: explicit warning when pretrained=True requested for custom lightweight ViTs."""
        for variant in ("vit_s_16", "vit_t_16"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                encoder = ImageEncoder(embed_dim=256, vit_variant=variant, pretrained=True)

            self.assertTrue(encoder.pretrained_requested)
            self.assertFalse(encoder.is_pretrained)
            self.assertTrue(
                any(variant in str(w.message) and "random initialization" in str(w.message).lower() for w in caught),
                f"Expected explicit random-init warning for '{variant}', got: {[str(w.message) for w in caught]}",
            )
            _release(encoder)

    def test_06_existing_vit_b_16_checkpoint_and_mismatch_rejection(self) -> None:
        """Test 14 & registry mismatch rejection."""
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        ckpt_path = os.path.join(repo_root, "best_global_model.pt")
        if not os.path.isfile(ckpt_path):
            self.skipTest("best_global_model.pt not found locally.")

        state_dict = extract_state_dict(
            torch.load(ckpt_path, map_location="cpu", weights_only=True)
        )

        # Compatible vit_b_16 loads strictly
        b16_model = MultimodalNet(num_clinical_features=8, vit_variant="vit_b_16", pretrained=False)
        validate_checkpoint_state_dict(state_dict, b16_model)
        b16_model.load_state_dict(state_dict, strict=True)
        _release(b16_model)

        # Incompatible lightweight variants are cleanly rejected by existing model_registry validator
        for variant in ("vit_s_16", "vit_t_16"):
            lw_model = MultimodalNet(num_clinical_features=8, vit_variant=variant, pretrained=False)
            with self.assertRaises(ValueError):
                validate_checkpoint_state_dict(state_dict, lw_model)
            _release(lw_model)

        _release(state_dict)

    def test_07_invalid_variant_names_rejected(self) -> None:
        """Test 16: invalid or non-ViT torchvision names raise clear ValueError."""
        for bad_name in ("vit_nonexistent", "vit_tiny_99", "resnet18", "maxvit_t"):
            with self.assertRaises(ValueError):
                ImageEncoder(embed_dim=256, vit_variant=bad_name, pretrained=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)

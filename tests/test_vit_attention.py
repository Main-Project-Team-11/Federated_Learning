"""
tests/test_vit_attention.py
Focused unit & integration tests for Akash's 75% Milestone (Phase 2):
  - models/vit_attention_hook.py (VitAttentionHook & normalize_cls_attention)
  - ImageEncoder & MultimodalNet optional return_attention integration

All tests use pretrained=False and synthetic tensors (no downloads required).
Models are instantiated and released sequentially to keep memory usage low.
"""
import gc
import os
import sys
import unittest

import torch
import torch.nn as nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models import (
    FusionClassifier,
    ImageEncoder,
    MultimodalNet,
    TransformerFusion,
    VitAttentionHook,
)
from models.model_registry import extract_state_dict, validate_checkpoint_state_dict
from models.vit_attention_hook import normalize_cls_attention


def _release(*objs) -> None:
    for obj in objs:
        del obj
    gc.collect()


def _hook_counts(module: nn.Module) -> tuple[int, int]:
    """Return (num_pre_hooks, num_forward_hooks) registered on a module."""
    return len(module._forward_pre_hooks), len(module._forward_hooks)


class TestVitAttentionExtraction(unittest.TestCase):
    """Covers Phase 2 requirements 1–15 sequentially to minimize RAM usage."""

    def test_01_vit_b_16_default_and_attention_forward_2dim_and_8dim(self) -> None:
        """Tests 1, 2, 3 (vit_b_16), 4 (2 & 8 features), 5 (B=1 & B=2), 6, 8, 15."""
        for num_features in (2, 8):
            torch.manual_seed(42 + num_features)
            model = MultimodalNet(
                num_clinical_features=num_features,
                vit_variant="vit_b_16",
                pretrained=False,
                fusion_type="transformer",
            )
            model.eval()

            for batch_size in (1, 2):
                images = torch.randn(batch_size, 3, 224, 224)
                clinical = torch.randn(batch_size, num_features)

                with torch.no_grad():
                    default_out = model(images, clinical)
                    attn_out = model(images, clinical, return_attention=True)

                # Test 1: default forward returns single logits tensor
                self.assertIsInstance(default_out, torch.Tensor)
                self.assertEqual(default_out.shape, (batch_size, 1))
                self.assertEqual(default_out.dtype, torch.float32)

                # Test 2: return_attention=True returns (logits, attention_map)
                self.assertIsInstance(attn_out, tuple)
                self.assertEqual(len(attn_out), 2)
                logits_attn, attn_map = attn_out
                self.assertEqual(logits_attn.shape, (batch_size, 1))

                # Test 3 (vit_b_16) & 6: finite, float32, detached, in [0.0, 1.0]
                self.assertEqual(attn_map.shape, (batch_size, 14, 14))
                self.assertEqual(attn_map.dtype, torch.float32)
                self.assertFalse(attn_map.requires_grad)
                self.assertTrue(torch.isfinite(attn_map).all())
                self.assertGreaterEqual(attn_map.min().item(), 0.0)
                self.assertLessEqual(attn_map.max().item(), 1.0)
                self.assertGreater(
                    attn_map.max().item() - attn_map.min().item(),
                    0.0,
                    "Expected non-trivial spatial variation for random input.",
                )

                # Test 8: numerical equivalence within float32 SDPA vs eager MHA tolerance
                max_diff = (default_out - logits_attn).abs().max().item()
                self.assertTrue(
                    torch.allclose(default_out, logits_attn, atol=1e-4, rtol=1e-4),
                    f"Logit mismatch (max_diff={max_diff:.6e}) for "
                    f"num_features={num_features}, B={batch_size}",
                )

                # Test 15 & state preservation
                self.assertFalse(model.training)
                target_attn = model.image_encoder.vit.encoder.layers[-1].self_attention
                self.assertEqual(_hook_counts(target_attn), (0, 0))

            _release(model)

    def test_02_vit_b_32_attention_shape_and_concat_fusion(self) -> None:
        """Tests 3 (vit_b_32 -> 7x7) and 14 (concat FusionClassifier compatibility)."""
        torch.manual_seed(7)
        model = MultimodalNet(
            num_clinical_features=2,
            vit_variant="vit_b_32",
            pretrained=False,
            fusion_type="concat",
        )
        self.assertIsInstance(model.fusion_classifier, FusionClassifier)
        model.eval()

        images = torch.randn(2, 3, 224, 224)
        clinical = torch.randn(2, 2)
        with torch.no_grad():
            default_logits = model(images, clinical)
            logits, attn_map = model(images, clinical, return_attention=True)

        self.assertEqual(default_logits.shape, (2, 1))
        self.assertEqual(logits.shape, (2, 1))
        self.assertEqual(attn_map.shape, (2, 7, 7))
        self.assertEqual(attn_map.dtype, torch.float32)
        self.assertFalse(attn_map.requires_grad)
        self.assertTrue(torch.isfinite(attn_map).all())
        self.assertGreaterEqual(attn_map.min().item(), 0.0)
        self.assertLessEqual(attn_map.max().item(), 1.0)
        self.assertTrue(torch.allclose(default_logits, logits, atol=1e-4, rtol=1e-4))

        _release(model)

    def test_03_image_encoder_and_raw_per_head_attention(self) -> None:
        """Verify ImageEncoder.forward(return_attention=...) and raw 4D per-head weights."""
        torch.manual_seed(11)
        encoder = ImageEncoder(embed_dim=256, vit_variant="vit_b_32", pretrained=False)
        encoder.eval()
        images = torch.randn(2, 3, 224, 224)

        with torch.no_grad():
            emb_only = encoder(images)
            emb, attn_map = encoder(images, return_attention=True)

        self.assertIsInstance(emb_only, torch.Tensor)
        self.assertEqual(emb_only.shape, (2, 256))
        self.assertEqual(emb.shape, (2, 256))
        self.assertEqual(attn_map.shape, (2, 7, 7))
        self.assertTrue(torch.allclose(emb_only, emb, atol=1e-4, rtol=1e-4))

        # Verify raw per-head 4D attention capture on a non-final layer (layer_index=0)
        hook = VitAttentionHook(encoder.vit, layer_index=0)
        with torch.no_grad():
            with hook.capture():
                _ = encoder.vit(images)
                raw = hook.get_raw_attention()
                spatial = hook.get_spatial_attention_map()
        hook.clear()

        self.assertEqual(raw.shape, (2, 12, 50, 50))
        self.assertFalse(raw.requires_grad)
        self.assertEqual(spatial.shape, (2, 7, 7))
        self.assertEqual(_hook_counts(encoder.vit.encoder.layers[0].self_attention), (0, 0))

        _release(encoder)

    def test_04_uniform_attention_map_safety(self) -> None:
        """Test 7: uniform and near-uniform attention maps produce finite zeros without NaN/Inf."""
        batch_size, num_heads, grid_h, grid_w = 3, 12, 14, 14
        seq_len = 1 + grid_h * grid_w

        # Sample 0: exact constant; Sample 1: all zeros; Sample 2: sub-eps variation
        raw = torch.zeros(batch_size, num_heads, seq_len, seq_len, dtype=torch.float32)
        raw[0].fill_(1.0 / seq_len)
        raw[1].fill_(0.0)
        raw[2].fill_(0.5)
        raw[2, :, 0, 1] += 1e-10

        out = normalize_cls_attention(raw, grid_size=(grid_h, grid_w), eps=1e-8)
        self.assertEqual(out.shape, (batch_size, grid_h, grid_w))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))

        # Mixed batch: sample 0 uniform, sample 1 non-uniform
        mixed = torch.full((2, num_heads, seq_len, seq_len), 0.25, dtype=torch.float32)
        mixed[1, :, 0, 1] = 0.9
        mixed[1, :, 0, 2] = 0.1
        mixed_out = normalize_cls_attention(mixed, grid_size=(grid_h, grid_w), eps=1e-8)
        self.assertTrue(torch.equal(mixed_out[0], torch.zeros(grid_h, grid_w)))
        self.assertAlmostEqual(mixed_out[1].min().item(), 0.0, places=6)
        self.assertAlmostEqual(mixed_out[1].max().item(), 1.0, places=6)

    def test_05_repeated_extraction_no_hook_accumulation_or_stale_results(self) -> None:
        """Test 10: repeated extraction leaves zero hooks and produces fresh maps."""
        torch.manual_seed(99)
        model = MultimodalNet(
            num_clinical_features=8,
            vit_variant="vit_b_32",
            pretrained=False,
            fusion_type="transformer",
        )
        self.assertIsInstance(model.fusion_classifier, TransformerFusion)
        model.eval()
        target_attn = model.image_encoder.vit.encoder.layers[-1].self_attention

        img_a = torch.randn(1, 3, 224, 224)
        img_b = torch.randn(1, 3, 224, 224)
        clin = torch.randn(1, 8)

        maps = []
        with torch.no_grad():
            for img in (img_a, img_b, img_a):
                _, attn_map = model(img, clin, return_attention=True)
                self.assertEqual(_hook_counts(target_attn), (0, 0))
                maps.append(attn_map.clone())

        self.assertFalse(torch.allclose(maps[0], maps[1]))
        self.assertTrue(torch.allclose(maps[0], maps[2], atol=1e-6))

        _release(model)

    def test_06_hook_cleanup_on_exception(self) -> None:
        """Test 11: temporary hooks and stale tensors are cleaned up on exceptions."""
        model = ImageEncoder(embed_dim=256, vit_variant="vit_b_32", pretrained=False)
        model.eval()
        hook = VitAttentionHook(model.vit, layer_index=-1)
        target_attn = hook.target_attention

        # Case A: exception raised directly inside capture block
        with self.assertRaises(RuntimeError):
            with hook.capture():
                self.assertEqual(_hook_counts(target_attn), (1, 1))
                raise RuntimeError("simulated failure inside capture")

        self.assertEqual(_hook_counts(target_attn), (0, 0))
        with self.assertRaises(RuntimeError):
            hook.get_raw_attention()

        # Case B: exception raised during forward pass (bad image height)
        bad_images = torch.randn(1, 3, 128, 128)
        with self.assertRaises(AssertionError):
            model(bad_images, return_attention=True)
        self.assertEqual(_hook_counts(target_attn), (0, 0))

        _release(model)

    def test_07_backward_pass_after_attention_extraction(self) -> None:
        """Test 9: training state is preserved and normal backward works after extraction."""
        torch.manual_seed(123)
        model = MultimodalNet(
            num_clinical_features=8,
            vit_variant="vit_b_32",
            pretrained=False,
            fusion_type="transformer",
        )
        model.train()
        images = torch.randn(2, 3, 224, 224)
        clinical = torch.randn(2, 8)
        labels = torch.tensor([[1.0], [0.0]])

        # Attention extraction does not silently flip train() -> eval()
        logits_attn, attn_map = model(images, clinical, return_attention=True)
        self.assertTrue(model.training)
        self.assertFalse(attn_map.requires_grad)
        self.assertTrue(logits_attn.requires_grad)

        # Normal training forward + backward pass without attention extraction
        criterion = nn.BCEWithLogitsLoss()
        model.zero_grad(set_to_none=True)
        logits = model(images, clinical)
        loss = criterion(logits, labels)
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
        self.assertGreater(img_grads, 0)
        self.assertGreater(clin_grads, 0)
        self.assertGreater(fusion_grads, 0)

        target_attn = model.image_encoder.vit.encoder.layers[-1].self_attention
        self.assertEqual(_hook_counts(target_attn), (0, 0))

        _release(model)

    def test_08_state_dict_parity_and_existing_checkpoint_strict_load(self) -> None:
        """Tests 12 & 13: state_dict unchanged and strict load of existing checkpoint works."""
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        ckpt_candidates = [
            os.path.join(repo_root, "best_global_model.pt"),
            os.path.join(repo_root, "checkpoints", "global_model_init.pt"),
        ]
        ckpt_path = next((p for p in ckpt_candidates if os.path.isfile(p)), None)
        if ckpt_path is None:
            self.skipTest("No existing compatible vit_b_16 8-dim checkpoint found locally.")

        state_obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state_dict = extract_state_dict(state_obj)

        model = MultimodalNet(
            num_clinical_features=8,
            vit_variant="vit_b_16",
            pretrained=False,
            fusion_type="transformer",
        )

        # Verify exact key and shape parity via model_registry validator
        validate_checkpoint_state_dict(state_dict, model)
        load_res = model.load_state_dict(state_dict, strict=True)
        self.assertEqual(load_res.missing_keys, [])
        self.assertEqual(load_res.unexpected_keys, [])

        # Run a quick CPU inference with attention on the loaded checkpoint
        model.eval()
        images = torch.randn(1, 3, 224, 224)
        clinical = torch.randn(1, 8)
        with torch.no_grad():
            default_logits = model(images, clinical)
            attn_logits, attn_map = model(images, clinical, return_attention=True)

        self.assertEqual(attn_map.shape, (1, 14, 14))
        self.assertEqual(attn_map.dtype, torch.float32)
        self.assertTrue(torch.isfinite(attn_map).all())
        self.assertTrue(torch.allclose(default_logits, attn_logits, atol=1e-4, rtol=1e-4))

        _release(model, state_dict, state_obj)


if __name__ == "__main__":
    unittest.main(verbosity=2)

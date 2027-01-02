"""
models/vit_attention_hook.py
FedMed ViT Attention Extraction Utility — Akash's 75% Milestone (Phase 2).

Extracts per-head self-attention weights from a torchvision Vision Transformer
(ViT) encoder block and converts the [CLS]-to-patch attention into a normalized
2D spatial attention map suitable for explainability visualization.

Key design guarantees:
  - Handles torchvision's hardcoded ``need_weights=False`` inside
    ``EncoderBlock.forward`` using scoped ``register_forward_pre_hook(..., with_kwargs=True)``
    and ``register_forward_hook`` — no permanent monkey-patching.
  - Adds zero trainable parameters or persistent buffers (100% state_dict safe).
  - Removes all temporary hooks in a ``finally`` block, including on exceptions.
  - Detaches captured attention tensors immediately to avoid retaining autograd
    graphs or stale results across calls.
  - Dynamically infers spatial grid dimensions from ``vit.image_size`` and
    ``vit.patch_size`` (e.g., 14x14 for vit_b_16, 7x7 for vit_b_32).

Note:
  The extracted map represents forward CLS-to-patch self-attention weights, NOT
  gradient-based Grad-CAM or a clinically validated lesion localization map.
  For inference/visualization, run with ``model.eval()`` and ``torch.no_grad()``.
"""
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn


def _resolve_hw(value: int | tuple[int, int] | list[int], name: str) -> tuple[int, int]:
    """Normalize an int or 2-tuple image/patch dimension into (height, width)."""
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}.")
        return value, value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        h, w = int(value[0]), int(value[1])
        if h <= 0 or w <= 0:
            raise ValueError(f"{name} entries must be positive, got {value}.")
        return h, w
    raise ValueError(f"Unsupported {name} format: {value!r}.")


def normalize_cls_attention(
    attention_weights: torch.Tensor,
    grid_size: tuple[int, int],
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Convert per-head ViT attention weights into normalized CLS-to-patch maps.

    Args:
        attention_weights: Self-attention tensor with shape
            ``[B, num_heads, seq_len, seq_len]`` where ``seq_len = 1 + H_p * W_p``.
        grid_size: Spatial patch grid ``(grid_height, grid_width)``.
        eps: Stability threshold below which a sample's attention map is treated
            as uniform and mapped safely to zeros (no division by zero/NaN/Inf).

    Returns:
        Detached float32 spatial attention tensor with shape
        ``[B, grid_height, grid_width]`` normalized per sample to ``[0.0, 1.0]``
        on the same device as ``attention_weights``.
    """
    if attention_weights.ndim != 4:
        raise ValueError(
            f"Expected 4D attention tensor [B, num_heads, seq_len, seq_len], "
            f"got shape {tuple(attention_weights.shape)}."
        )

    batch_size, _, seq_q, seq_k = attention_weights.shape
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    expected_seq_len = 1 + grid_h * grid_w

    if seq_q != expected_seq_len or seq_k != expected_seq_len:
        raise ValueError(
            f"Attention sequence dimensions ({seq_q}, {seq_k}) do not match "
            f"expected (1 + {grid_h}*{grid_w} = {expected_seq_len})."
        )

    # Extract CLS token attention over spatial patch tokens: [B, num_heads, N_patches]
    cls_to_patch = attention_weights[:, :, 0, 1:].detach().to(dtype=torch.float32)

    # Average across attention heads and reshape to spatial grid: [B, H_p, W_p]
    head_avg = cls_to_patch.mean(dim=1)
    flat = head_avg.reshape(batch_size, -1)

    # Per-sample numerically stable min-max normalization into [0.0, 1.0]
    min_vals = flat.min(dim=1, keepdim=True).values
    max_vals = flat.max(dim=1, keepdim=True).values
    value_range = max_vals - min_vals
    non_uniform = value_range > eps

    safe_denom = torch.where(non_uniform, value_range, torch.ones_like(value_range))
    normalized = (flat - min_vals) / safe_denom
    normalized = torch.where(non_uniform, normalized, torch.zeros_like(normalized))

    return normalized.reshape(batch_size, grid_h, grid_w).clamp(0.0, 1.0)


class VitAttentionHook:
    """
    Scoped attention extractor for torchvision Vision Transformer models.

    Usage:
        hook = VitAttentionHook(image_encoder.vit, layer_index=-1)
        model.eval()
        with torch.no_grad():
            with hook.capture():
                logits = model(images, clinical)
                attn_map = hook.get_spatial_attention_map()
        hook.clear()

    Args:
        vit_model: A torchvision ``VisionTransformer`` module exposing
            ``encoder.layers``, ``image_size``, and ``patch_size``.
        layer_index: Index of the encoder block to capture (default: ``-1``,
            the final encoder block). Supports negative indices.
    """

    def __init__(self, vit_model: nn.Module, layer_index: int = -1) -> None:
        if not hasattr(vit_model, "encoder") or not hasattr(vit_model.encoder, "layers"):
            raise ValueError(
                "vit_model must be a torchvision VisionTransformer with 'encoder.layers'."
            )

        layers = vit_model.encoder.layers
        num_layers = len(layers)
        if num_layers == 0:
            raise ValueError("vit_model.encoder.layers is empty.")

        resolved_index = layer_index if layer_index >= 0 else num_layers + layer_index
        if not 0 <= resolved_index < num_layers:
            raise IndexError(
                f"layer_index {layer_index} out of range for ViT with {num_layers} layers."
            )

        target_block = layers[resolved_index]
        if not hasattr(target_block, "self_attention") or not isinstance(
            target_block.self_attention, nn.MultiheadAttention
        ):
            raise TypeError(
                f"Encoder block {resolved_index} does not expose an nn.MultiheadAttention "
                f"'self_attention' module."
            )

        if not hasattr(vit_model, "image_size") or not hasattr(vit_model, "patch_size"):
            raise ValueError(
                "vit_model must expose 'image_size' and 'patch_size' attributes."
            )

        img_h, img_w = _resolve_hw(vit_model.image_size, "image_size")
        patch_h, patch_w = _resolve_hw(vit_model.patch_size, "patch_size")
        if img_h % patch_h != 0 or img_w % patch_w != 0:
            raise ValueError(
                f"image_size {(img_h, img_w)} is not divisible by patch_size {(patch_h, patch_w)}."
            )

        self.vit_model = vit_model
        self.layer_index = resolved_index
        self.target_block = target_block
        self.target_attention: nn.MultiheadAttention = target_block.self_attention
        self.num_heads: int = self.target_attention.num_heads
        self.grid_height: int = img_h // patch_h
        self.grid_width: int = img_w // patch_w
        self.num_patches: int = self.grid_height * self.grid_width

        self._raw_attention: torch.Tensor | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _pre_hook(self, module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        """Override torchvision's hardcoded need_weights=False to request per-head weights."""
        updated_kwargs = dict(kwargs)
        # Only override kwargs if not passed positionally (torchvision passes q, k, v + kwargs)
        if len(args) <= 5:
            updated_kwargs["need_weights"] = True
            updated_kwargs["average_attn_weights"] = False
        return args, updated_kwargs

    def _forward_hook(self, module: nn.Module, args: tuple, output: object) -> None:
        """Capture detached per-head attention weights [B, num_heads, seq_len, seq_len]."""
        if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
            raise RuntimeError(
                "Expected nn.MultiheadAttention to return per-head attention weights "
                "when need_weights=True, but received None."
            )
        attn = output[1].detach()
        if attn.ndim != 4:
            raise RuntimeError(
                f"Expected 4D per-head attention weights [B, num_heads, S, S], "
                f"got shape {tuple(attn.shape)}."
            )
        self._raw_attention = attn

    @contextmanager
    def capture(self) -> Iterator["VitAttentionHook"]:
        """
        Temporarily register attention hooks for the duration of a forward pass.

        Guarantees removal of all temporary hooks in a ``finally`` block even if
        an exception is raised during forward execution.
        """
        if self._handles:
            raise RuntimeError("VitAttentionHook.capture() is already active on this instance.")

        self._raw_attention = None
        pre_handle = self.target_attention.register_forward_pre_hook(
            self._pre_hook, with_kwargs=True
        )
        fwd_handle = self.target_attention.register_forward_hook(self._forward_hook)
        self._handles = [pre_handle, fwd_handle]

        succeeded = False
        try:
            yield self
            succeeded = True
        finally:
            for handle in self._handles:
                handle.remove()
            self._handles = []
            if not succeeded:
                self._raw_attention = None

    def clear(self) -> None:
        """Release any stored attention tensor reference."""
        self._raw_attention = None

    def get_raw_attention(self) -> torch.Tensor:
        """Return captured detached per-head attention weights [B, num_heads, S, S]."""
        if self._raw_attention is None:
            raise RuntimeError(
                "No attention weights captured. Run a forward pass inside 'with hook.capture():'."
            )
        return self._raw_attention

    def get_spatial_attention_map(self, eps: float = 1e-8) -> torch.Tensor:
        """
        Return normalized CLS-to-patch attention map [B, grid_height, grid_width].

        Each sample is independently normalized to [0.0, 1.0] in float32.
        """
        raw = self.get_raw_attention()
        return normalize_cls_attention(
            raw,
            grid_size=(self.grid_height, self.grid_width),
            eps=eps,
        )

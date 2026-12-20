"""
models/transformer_fusion.py
FedMed Transformer Encoder Multimodal Fusion — Akash's 50% Milestone Deliverable.

Replaces naive concatenation-based fusion with a Transformer Encoder module
(inspired by Khader et al., 2023) that models cross-modal interactions between
ViT image embeddings (h_img) and clinical MLP embeddings (h_clin).

Architecture:
    h_img  [B, img_dim]  ──> Linear(img_dim, fused_dim)  ──> tok_img  [B, 1, fused_dim]
    h_clin [B, clin_dim] ──> Linear(clin_dim, fused_dim) ──> tok_clin [B, 1, fused_dim]
                                                                    │
                                            concat(dim=1) ──> [B, 2, fused_dim]
                                                                    │
                                            nn.TransformerEncoder (nheads, num_layers)
                                                                    │
                                            mean pool(dim=1) ──> [B, fused_dim]
                                                                    │
                                            LayerNorm -> Dropout -> Linear(fused_dim, 1)
                                                                    │
                                            logits [B, 1] (unnormalized, for BCEWithLogitsLoss)
"""
import torch
import torch.nn as nn


class TransformerFusion(nn.Module):
    """
    Transformer Encoder-based Multimodal Fusion and Binary Classification Head.

    Projects visual embeddings (h_img) and clinical embeddings (h_clin) into a
    shared embedding space, represents each modality as a token, applies a
    multi-layer Transformer Encoder to model inter-modal dependencies, pools the
    contextualized tokens, and outputs unnormalized binary pneumonia logits.

    Args:
        img_dim:         Dimension of input image embeddings (default: 256).
        clin_dim:        Dimension of input clinical embeddings (default: 64).
        fused_dim:       Shared Transformer embedding dimension d_model (default: 256).
        nheads:          Number of attention heads in TransformerEncoderLayer (default: 4).
        num_layers:      Number of stacked TransformerEncoderLayer blocks (default: 1).
        dim_feedforward: Feedforward hidden dimension inside Transformer layers.
                         Defaults to ``2 * fused_dim`` if None.
        dropout:         Dropout probability for Transformer layers and classifier head (default: 0.1).
    """

    def __init__(
        self,
        img_dim: int = 256,
        clin_dim: int = 64,
        fused_dim: int = 256,
        nheads: int = 4,
        num_layers: int = 1,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        if fused_dim <= 0:
            raise ValueError(f"fused_dim must be positive, got {fused_dim}.")
        if nheads <= 0 or fused_dim % nheads != 0:
            raise ValueError(
                f"fused_dim ({fused_dim}) must be divisible by nheads ({nheads})."
            )
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")

        ff_dim = dim_feedforward if dim_feedforward is not None else fused_dim * 2

        self.img_dim = img_dim
        self.clin_dim = clin_dim
        self.fused_dim = fused_dim
        self.nheads = nheads
        self.num_layers = num_layers

        # Project each modality into the shared Transformer token space
        self.proj_img = nn.Linear(img_dim, fused_dim)
        self.proj_clin = nn.Linear(clin_dim, fused_dim)

        # Transformer Encoder for cross-modal attention and feature interaction
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fused_dim,
            nhead=nheads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Post-pooling normalization and binary classification head
        self.norm = nn.LayerNorm(fused_dim)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(fused_dim, 1)

    def forward(
        self, h_img: torch.Tensor, h_clin: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            h_img:  Visual embeddings  [B, img_dim],  float32.
            h_clin: Clinical embeddings [B, clin_dim], float32.

        Returns:
            Unnormalized logits [B, 1], float32.
            (Directly compatible with nn.BCEWithLogitsLoss.)
        """
        if h_img.ndim != 2 or h_clin.ndim != 2:
            raise ValueError(
                f"Expected 2D tensors [B, D] for h_img and h_clin, "
                f"got shapes {tuple(h_img.shape)} and {tuple(h_clin.shape)}."
            )
        if h_img.shape[0] != h_clin.shape[0]:
            raise ValueError(
                f"Batch size mismatch: h_img has B={h_img.shape[0]}, "
                f"h_clin has B={h_clin.shape[0]}."
            )

        # Project to shared space and add token sequence dimension: [B, 1, fused_dim]
        tok_img = self.proj_img(h_img).unsqueeze(1)
        tok_clin = self.proj_clin(h_clin).unsqueeze(1)

        # Concatenate into 2-token multimodal sequence: [B, 2, fused_dim]
        tokens = torch.cat([tok_img, tok_clin], dim=1)

        # Model cross-modal interactions via Transformer Encoder
        fused = self.transformer_encoder(tokens)

        # Mean-pool across modality tokens: [B, fused_dim]
        pooled = self.norm(fused.mean(dim=1))
        logits = self.classifier(self.dropout(pooled))
        return logits

"""Spatial Reference Cross-Attention Handwriting Generator.

Each character token from CharacterTextEncoder attends directly to the
writer's spatial reference ink patches (4 x 32 grid per reference line)
before constructing the 2D canvas, enabling writer-specific letterforms,
slant, and cursive connections rather than global boldness-only modulation.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.generator_v3 import (
    AdaINResBlock,
    MonotonicTextCanvas,
    WriterPatchDiscriminator,
)
from models.text_encoder import CharacterTextEncoder


@torch.no_grad()
def extract_spatial_style_tokens(
    style_encoder: nn.Module,
    support_images: torch.Tensor,
    support_widths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract (1) global 256-d style embedding, (2) spatial patch tokens (B, N, 256),
    and (3) boolean validity mask (B, N) from support_images (B, K, 1, 64, 512).
    """
    bsz, k, c, h, w = support_images.shape
    flat_im = support_images.view(bsz * k, c, h, w)
    flat_w = support_widths.view(bsz * k)

    x = style_encoder.stem(flat_im)
    x = style_encoder.down1(x)
    x = style_encoder.down2(x)
    x = style_encoder.down3(x)  # (B*K, 256, 4, 32)

    fh, fw = x.shape[2], x.shape[3]
    valid_fw = torch.div(flat_w + 15, 16, rounding_mode="floor").clamp(min=1)
    pos = torch.arange(fw, device=x.device).unsqueeze(0)
    col_mask = pos < valid_fw.unsqueeze(1)  # (B*K, fw)

    # Global pooled embedding (matches WriterStyleEncoder.encode)
    mask_4d = col_mask[:, None, None, :].to(x.dtype)
    denom = (valid_fw.clamp(min=1) * fh).to(x.dtype).unsqueeze(1)
    pooled = (x * mask_4d).sum(dim=(2, 3)) / denom
    emb = F.normalize(style_encoder.projection(pooled), p=2, dim=1)
    global_emb = F.normalize(emb.view(bsz, k, -1).mean(dim=1), p=2, dim=1)

    # Spatial tokens: (B*K, 256, 4, 32) -> (B, K*4*32, 256)
    tokens = x.permute(0, 2, 3, 1).contiguous().view(bsz, k * fh * fw, -1)
    token_mask = (
        col_mask.unsqueeze(1)
        .expand(bsz * k, fh, fw)
        .contiguous()
        .view(bsz, k * fh * fw)
    )
    return global_emb, tokens, token_mask


class SpatialCrossAttnLayer(nn.Module):
    """Character-to-reference-patch cross-attention + FFN."""

    def __init__(self, dim: int = 256, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_kv = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q_seq: torch.Tensor,
        kv_seq: torch.Tensor,
        kv_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        q = self.norm1(q_seq)
        kv = self.norm_kv(kv_seq)
        attn_out, _ = self.cross_attn(
            query=q,
            key=kv,
            value=kv,
            key_padding_mask=~kv_valid_mask.bool(),
            need_weights=False,
        )
        x = q_seq + attn_out
        return x + self.ffn(self.norm2(x))


class SpatialHandwritingGenerator(nn.Module):
    """Spatial cross-attention + AdaIN handwriting line generator (H=64)."""

    def __init__(
        self,
        vocab_size: int,
        style_dim: int = 256,
        latent_dim: int = 64,
        embedding_dim: int = 96,
        text_hidden_size: int = 128,
        text_layers: int = 2,
    ) -> None:
        super().__init__()
        self.style_dim = style_dim
        self.latent_dim = latent_dim
        text_dim = text_hidden_size * 2  # 256
        cond_dim = 256

        self.text_encoder = CharacterTextEncoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=text_hidden_size,
            num_layers=text_layers,
            dropout=0.1,
        )

        self.ref_proj = nn.Sequential(
            nn.Linear(style_dim, text_dim),
            nn.LayerNorm(text_dim),
        )
        self.cross_layers = nn.ModuleList(
            [
                SpatialCrossAttnLayer(dim=text_dim, num_heads=4, dropout=0.1),
                SpatialCrossAttnLayer(dim=text_dim, num_heads=4, dropout=0.1),
            ]
        )

        self.style_mlp = nn.Sequential(
            nn.Linear(style_dim + latent_dim, cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(inplace=True),
        )

        self.canvas = MonotonicTextCanvas(text_dim=text_dim, canvas_channels=256)

        self.block1 = AdaINResBlock(256, 256, cond_dim, upsample=False)
        self.up1 = AdaINResBlock(256, 192, cond_dim, upsample=True)
        self.up2 = AdaINResBlock(192, 128, cond_dim, upsample=True)
        self.up3 = AdaINResBlock(128, 64, cond_dim, upsample=True)
        self.refine = AdaINResBlock(64, 64, cond_dim, upsample=False)
        self.head = nn.Sequential(
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=3, padding=1),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        text_lengths: torch.Tensor,
        global_style: torch.Tensor,
        ref_tokens: torch.Tensor,
        ref_mask: torch.Tensor,
        target_widths: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        bsz = tokens.shape[0]
        device = tokens.device
        if z is None:
            z = torch.zeros(bsz, self.latent_dim, device=device, dtype=global_style.dtype)

        text_features, _, text_mask = self.text_encoder(tokens, text_lengths)
        ref_kv = self.ref_proj(ref_tokens)
        for layer in self.cross_layers:
            text_features = layer(text_features, ref_kv, ref_mask)

        cond = self.style_mlp(torch.cat([global_style, z], dim=-1))
        h = self.canvas(text_features, text_lengths, target_widths)
        h = self.block1(h, cond)
        h = self.up1(h, cond)
        h = self.up2(h, cond)
        h = self.up3(h, cond)
        h = self.refine(h, cond)
        out = torch.sigmoid(self.head(h))

        max_w = int(target_widths.max().item())
        if out.shape[-1] > max_w:
            out = out[..., :max_w]
        elif out.shape[-1] < max_w:
            out = F.pad(out, (0, max_w - out.shape[-1]), value=1.0)

        positions = torch.arange(out.shape[-1], device=device).unsqueeze(0)
        valid_mask = (positions < target_widths.to(device).unsqueeze(1))[:, None, None, :]
        out = out * valid_mask.to(out.dtype) + (1.0 - valid_mask.to(out.dtype))

        return {"reconstruction": out, "text_mask": text_mask}

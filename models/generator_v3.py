"""Style-modulated handwriting generator v3 and projection PatchGAN discriminator.

Unlike generator v2 (which fed a Times New Roman pixel image into the decoder),
v3 builds a 2D feature canvas directly from character tokens via monotonic
cross-attention and modulates every decoder residual block with AdaIN/FiLM
conditioned on the writer style embedding and latent noise vector.
"""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from models.text_encoder import CharacterTextEncoder


def _sinusoidal_1d(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return (1, length, dim) sinusoidal positional encodings."""
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    half = dim // 2
    div = torch.exp(
        torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half))
    )
    angles = positions * div.unsqueeze(0)
    enc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    if enc.shape[1] < dim:
        enc = F.pad(enc, (0, dim - enc.shape[1]))
    return enc.unsqueeze(0).to(dtype=dtype)


class StyleAdaIN2d(nn.Module):
    """Adaptive Instance Normalization conditioned on a style+latent vector."""

    def __init__(self, channels: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=False, eps=1e-5)
        self.fc = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        self.fc.bias.data[:channels] = 1.0  # identity scale at init

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.fc(cond).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        return self.norm(x) * gamma + beta


class AdaINResBlock(nn.Module):
    """2D residual block with AdaIN style modulation and optional upsampling."""

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, upsample: bool = False) -> None:
        super().__init__()
        self.upsample = upsample
        self.adain1 = StyleAdaIN2d(in_channels, cond_dim)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.adain2 = StyleAdaIN2d(out_channels, cond_dim)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.act(self.adain1(x, cond))
        if self.upsample:
            h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        h = self.conv1(h)
        h = self.act(self.adain2(h, cond))
        h = self.conv2(h)
        return h + self.skip(x)


class MonotonicTextCanvas(nn.Module):
    """Aligns character sequence features onto an (8 x W/8) 2D spatial canvas without periodicity."""

    def __init__(self, text_dim: int = 256, canvas_channels: int = 256, num_heads: int = 4) -> None:
        super().__init__()
        self.canvas_height = 8
        self.seq_proj = nn.Sequential(
            nn.Conv1d(text_dim, canvas_channels, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, canvas_channels),
            nn.SiLU(inplace=True),
            nn.Conv1d(canvas_channels, canvas_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, canvas_channels),
            nn.SiLU(inplace=True),
        )
        # Learned vertical profile for baseline, x-height, ascenders, descenders.
        self.row_embed = nn.Parameter(torch.randn(1, canvas_channels, self.canvas_height, 1) * 0.02)
        self.expand_conv = nn.Sequential(
            nn.Conv2d(canvas_channels, canvas_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, canvas_channels),
            nn.SiLU(inplace=True),
        )

    def forward(
        self,
        text_features: torch.Tensor,
        text_lengths: torch.Tensor,
        target_widths: torch.Tensor,
    ) -> torch.Tensor:
        bsz, _, dim = text_features.shape
        device = text_features.device
        dtype = text_features.dtype

        max_w_feat = max(1, int(torch.div(target_widths.max() + 7, 8, rounding_mode="floor").item()))
        aligned = torch.zeros(bsz, dim, max_w_feat, device=device, dtype=dtype)

        for i in range(bsz):
            t_len = max(1, int(text_lengths[i].item()))
            w_len = max(1, int(torch.div(target_widths[i] + 7, 8, rounding_mode="floor").item()))
            src = text_features[i : i + 1, :t_len, :].transpose(1, 2)  # (1, C, t_len)
            interp = F.interpolate(src, size=w_len, mode="linear", align_corners=False)
            aligned[i : i + 1, :, :w_len] = interp

        seq_feat = self.seq_proj(aligned)  # (B, C, max_w_feat)
        canvas = seq_feat.unsqueeze(2).expand(-1, -1, self.canvas_height, -1)
        canvas = canvas + self.row_embed
        return self.expand_conv(canvas)


class StyleModulatedHandwritingGenerator(nn.Module):
    """Text + writer-style conditioned handwriting line generator (H=64)."""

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
        cond_dim = 256

        self.text_encoder = CharacterTextEncoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=text_hidden_size,
            num_layers=text_layers,
            dropout=0.1,
        )
        text_dim = text_hidden_size * 2

        self.style_mlp = nn.Sequential(
            nn.Linear(style_dim + latent_dim, cond_dim),
            nn.SiLU(inplace=True),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(inplace=True),
        )

        self.canvas = MonotonicTextCanvas(text_dim=text_dim, canvas_channels=256, num_heads=4)

        # 8xW/8 -> 16xW/4 -> 32xW/2 -> 64xW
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
        style_embedding: torch.Tensor,
        target_widths: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        bsz = tokens.shape[0]
        device = tokens.device
        if z is None:
            z = torch.zeros(bsz, self.latent_dim, device=device, dtype=style_embedding.dtype)

        text_features, _, text_mask = self.text_encoder(tokens, text_lengths)
        cond = self.style_mlp(torch.cat([style_embedding, z], dim=-1))

        h = self.canvas(text_features, text_lengths, target_widths)
        h = self.block1(h, cond)
        h = self.up1(h, cond)
        h = self.up2(h, cond)
        h = self.up3(h, cond)
        h = self.refine(h, cond)
        out = torch.sigmoid(self.head(h))

        max_w = int(target_widths.max().item())
        # Pad or crop width to match target_widths.max() cleanly (round up to multiple of 8 may differ slightly)
        if out.shape[-1] > max_w:
            out = out[..., :max_w]
        elif out.shape[-1] < max_w:
            out = F.pad(out, (0, max_w - out.shape[-1]), value=1.0)

        # Mask padding columns to white (1.0)
        positions = torch.arange(out.shape[-1], device=device).unsqueeze(0)
        valid_mask = (positions < target_widths.to(device).unsqueeze(1))[:, None, None, :]
        out = out * valid_mask.to(out.dtype) + (1.0 - valid_mask.to(out.dtype))

        return {"reconstruction": out, "text_mask": text_mask}


class WriterPatchDiscriminator(nn.Module):
    """Spectral-normed PatchGAN discriminator with style projection conditioning."""

    def __init__(self, style_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.InstanceNorm2d(128, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False)),
            nn.InstanceNorm2d(256, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False)),
            nn.InstanceNorm2d(256, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.rf_head = spectral_norm(nn.Conv2d(256, 1, kernel_size=3, stride=1, padding=1))
        self.style_proj = spectral_norm(nn.Linear(style_dim, 256))

    def forward(self, image: torch.Tensor, style_embedding: torch.Tensor, widths: torch.Tensor) -> torch.Tensor:
        feat = self.net(image)  # (B, 256, H/8, W/8)
        patch_logits = self.rf_head(feat)  # (B, 1, H/8, W/8)
        proj = self.style_proj(style_embedding).unsqueeze(-1).unsqueeze(-1)
        style_score = (feat * proj).sum(dim=1, keepdim=True) / math.sqrt(256.0)
        logits = patch_logits + style_score

        w_feat = logits.shape[-1]
        valid_w = torch.div(widths + 7, 8, rounding_mode="floor").clamp(min=1).to(logits.device)
        pos = torch.arange(w_feat, device=logits.device).unsqueeze(0)
        mask = (pos < valid_w.unsqueeze(1))[:, None, None, :].to(logits.dtype)
        denom = mask.sum(dim=(2, 3), keepdim=False).clamp(min=1.0)
        return (logits * mask).sum(dim=(2, 3)) / denom

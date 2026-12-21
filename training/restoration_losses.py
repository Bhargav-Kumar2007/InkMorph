"""Reconstruction and edge-preservation losses for handwriting restoration."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def sobel_edges(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rgb = rgb.float()
    gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=rgb.device, dtype=rgb.dtype,
    ).view(1, 1, 3, 3) / 8.0
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=rgb.device, dtype=rgb.dtype,
    ).view(1, 1, 3, 3) / 8.0
    return F.conv2d(gray, kx, padding=1), F.conv2d(gray, ky, padding=1)


def restoration_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    edge_weight: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prediction = prediction.float()
    target = target.float()
    pixel_loss = F.l1_loss(prediction, target)
    pred_x, pred_y = sobel_edges(prediction)
    target_x, target_y = sobel_edges(target)
    edge_loss = 0.5 * (F.l1_loss(pred_x, target_x) + F.l1_loss(pred_y, target_y))
    total = pixel_loss + float(edge_weight) * edge_loss
    return total, pixel_loss, edge_loss


def ssim_score(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable-style SSIM estimate for reporting (not used as a loss)."""
    x = prediction.float()
    y = target.float()
    mu_x = F.avg_pool2d(x, kernel_size=7, stride=1, padding=3)
    mu_y = F.avg_pool2d(y, kernel_size=7, stride=1, padding=3)
    sigma_x = F.avg_pool2d(x * x, 7, 1, 3) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, 7, 1, 3) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 7, 1, 3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    return (numerator / denominator.clamp_min(1e-8)).mean()


def psnr_score(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = torch.mean((prediction.float() - target.float()) ** 2).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .image_io import load_rgb


def _safe_percent(numerator: int, denominator: int) -> float:
    return round(100.0 * numerator / max(1, denominator), 4)


def analyze_page(path: Path) -> dict:
    """Collect non-destructive page diagnostics with explicit pixel counts."""
    image = load_rgb(Path(path))
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    brightness_mean = float(np.mean(gray))
    brightness_median = float(np.median(gray))
    contrast_std = float(np.std(gray))
    saturation_mean = float(np.mean(hsv[:, :, 1]))

    hue, saturation, value = cv2.split(hsv)
    chromatic = saturation >= 35
    blue_mask = chromatic & (hue >= 85) & (hue <= 135) & (value >= 45)
    red_mask = chromatic & ((hue <= 12) | (hue >= 168)) & (value >= 45)
    green_mask = chromatic & (hue >= 36) & (hue <= 85) & (value >= 45)

    block_size = max(15, min(51, (min(height, width) // 20) | 1))
    if block_size % 2 == 0:
        block_size += 1
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, 11
    )

    horizontal_kernel_width = max(25, width // 12)
    vertical_kernel_height = max(25, height // 12)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_kernel_width, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_kernel_height))
    horizontal_candidates = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    vertical_candidates = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)

    foreground_pixels = int(cv2.countNonZero(binary))
    horizontal_pixels = int(cv2.countNonZero(horizontal_candidates))
    vertical_pixels = int(cv2.countNonZero(vertical_candidates))
    blue_count = int(np.count_nonzero(blue_mask))
    red_count = int(np.count_nonzero(red_mask))
    green_count = int(np.count_nonzero(green_mask))

    aspect_ratio = width / max(1, height)
    orientation_hint = "Landscape" if aspect_ratio > 1.25 else "Portrait" if aspect_ratio < 0.80 else "Near-square"

    return {
        "filename": Path(path).name,
        "width_px": int(width),
        "height_px": int(height),
        "orientation_hint": orientation_hint,
        "brightness_mean_0_255": round(brightness_mean, 2),
        "brightness_median_0_255": round(brightness_median, 2),
        "contrast_std_0_255": round(contrast_std, 2),
        "mean_saturation_0_255": round(saturation_mean, 2),
        "blue_cyan_pixel_count": blue_count,
        "blue_cyan_pixel_percent": _safe_percent(blue_count, height * width),
        "red_magenta_pixel_count": red_count,
        "red_magenta_pixel_percent": _safe_percent(red_count, height * width),
        "green_pixel_count": green_count,
        "green_pixel_percent": _safe_percent(green_count, height * width),
        "horizontal_structure_percent_of_foreground": _safe_percent(horizontal_pixels, foreground_pixels),
        "vertical_structure_percent_of_foreground": _safe_percent(vertical_pixels, foreground_pixels),
        "color_detection_rule": "HSV color candidates: saturation >= 35; blue hue 85–135; red hue <=12 or >=168.",
        "analysis_note": (
            "Color and line measurements are clues only. Pen strokes can share the colors and directions "
            "of notebook ruling. No cleanup has been applied. Percentages are paired with exact pixel counts."
        ),
    }

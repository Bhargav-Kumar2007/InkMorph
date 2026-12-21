"""Create paired synthetic ruled-handwriting images from clean IAM line crops.

The generated input contains notebook ruling; its target contains the exact
same handwriting and paper background without ruling. Original IAM files are
read-only and are never modified.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PATTERN_WEIGHTS = {
    "blue_ruled": 0.34,
    "grey_ruled": 0.18,
    "red_margin": 0.16,
    "graph": 0.14,
    "dotted": 0.10,
    "unruled": 0.08,
}

INK_PALETTE = [
    (24, 42, 62),      # blue-black
    (25, 52, 91),      # dark blue
    (28, 69, 111),     # blue gel
    (31, 38, 45),      # black ballpoint
    (20, 76, 78),      # blue-green
]

PAPER_PALETTE = [
    (250, 249, 244),
    (247, 247, 242),
    (244, 246, 247),
    (251, 250, 247),
]


@dataclass
class PairMetadata:
    pattern: str
    ink_rgb: tuple[int, int, int]
    rule_rgb: tuple[int, int, int]
    rotation_degrees: float
    spacing: int
    template_source: str = "built_in"
    rule_strength: str = "medium"
    rule_thickness: int = 1


def _safe_int(value: object, default: int) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def extract_ink_alpha(image_path: Path) -> Image.Image:
    """Extract a soft handwriting alpha mask from an IAM grayscale line.

    IAM line crops are dark handwriting on a light background. A robust
    percentile range retains anti-aliased strokes while suppressing faint
    background variation. This is a synthetic-data helper, not a general
    handwritten-ink segmentation algorithm.
    """
    with Image.open(image_path) as source:
        gray = np.asarray(source.convert("L"), dtype=np.float32)

    if gray.ndim != 2 or min(gray.shape) < 8:
        raise ValueError(f"Invalid or very small source line image: {image_path}")

    background = float(np.percentile(gray, 99.5))
    ink_level = float(np.percentile(gray, 1.0))
    contrast = max(background - ink_level, 35.0)

    alpha = np.clip((background - gray) / contrast, 0.0, 1.0)
    # A mild power curve retains anti-aliased edges without making weak
    # background noise fully opaque.
    alpha = np.power(alpha, 0.88)
    alpha[alpha < 0.045] = 0.0

    visible = alpha > 0.12
    ys, xs = np.where(visible)
    if len(xs) < 8 or len(ys) < 3:
        raise ValueError(f"Could not extract handwriting from: {image_path}")

    pad_x, pad_y = 8, 5
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(alpha.shape[1], int(xs.max()) + pad_x + 1)
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(alpha.shape[0], int(ys.max()) + pad_y + 1)
    cropped = np.uint8(np.clip(alpha[y0:y1, x0:x1] * 255.0, 0, 255))
    return Image.fromarray(cropped, mode="L")


def _make_paper(width: int, height: int, rng: np.random.Generator) -> Image.Image:
    base = np.asarray(PAPER_PALETTE[int(rng.integers(0, len(PAPER_PALETTE)))], dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    x_grad = (xx / max(width - 1, 1) - 0.5) * rng.uniform(-5.0, 5.0)
    y_grad = (yy / max(height - 1, 1) - 0.5) * rng.uniform(-7.0, 7.0)
    vignette = np.zeros((height, width), dtype=np.float32)
    if rng.random() < 0.35:
        cx = rng.uniform(0.0, width)
        cy = rng.uniform(0.0, height)
        sigma_x = rng.uniform(width * 0.35, width * 0.9)
        sigma_y = rng.uniform(height * 0.5, height * 1.8)
        vignette = -rng.uniform(2.0, 8.0) * np.exp(
            -(((xx - cx) ** 2) / (2 * sigma_x**2) + ((yy - cy) ** 2) / (2 * sigma_y**2))
        )
    noise = rng.normal(0.0, rng.uniform(0.45, 1.25), size=(height, width))
    luminance_delta = x_grad + y_grad + vignette + noise

    rgb = np.empty((height, width, 3), dtype=np.uint8)
    channel_jitter = rng.normal(0.0, 0.8, size=3)
    for channel in range(3):
        rgb[:, :, channel] = np.clip(base[channel] + luminance_delta + channel_jitter[channel], 0, 255)
    return Image.fromarray(rgb, mode="RGB")


def _blend_overlay(base: Image.Image, overlay: Image.Image) -> Image.Image:
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def _draw_rule_pattern(
    width: int,
    height: int,
    pattern: str,
    baseline_y: int,
    spacing: int,
    rng: np.random.Generator,
) -> tuple[Image.Image, tuple[int, int, int], str, int]:
    """Draw notebook ruling with wider, recorded strength variation."""
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if pattern == "blue_ruled":
        rule_rgb = (rng.integers(104, 174), rng.integers(143, 204), rng.integers(178, 231))
    elif pattern == "grey_ruled":
        shade = int(rng.integers(137, 204))
        rule_rgb = (shade, shade, shade)
    elif pattern == "red_margin":
        rule_rgb = (rng.integers(112, 170), rng.integers(149, 207), rng.integers(182, 231))
    elif pattern == "graph":
        shade = int(rng.integers(158, 212))
        rule_rgb = (max(0, shade - 12), shade, min(238, shade + 12))
    elif pattern == "dotted":
        rule_rgb = (rng.integers(130, 190), rng.integers(158, 211), rng.integers(185, 233))
    else:
        rule_rgb = (0, 0, 0)

    # Use faint/medium/strong rule profiles so the model does not learn only
    # the very pale ruling seen in the first pilot.
    strength = str(rng.choice(["faint", "medium", "strong"], p=[0.22, 0.48, 0.30]))
    strength_ranges = {"faint": (48, 91), "medium": (82, 145), "strong": (132, 205)}
    alpha_low, alpha_high = strength_ranges[strength]
    base_alpha = int(rng.integers(alpha_low, alpha_high + 1))
    thickness = int(rng.choice([1, 1, 2, 2, 3], p=[0.28, 0.18, 0.28, 0.18, 0.08]))

    def varied_color_and_alpha() -> tuple[int, int, int, int]:
        local_alpha = int(np.clip(base_alpha + rng.integers(-20, 21), 35, 220))
        jitter = rng.integers(-7, 8, size=3)
        rgb = np.clip(np.asarray(rule_rgb, dtype=np.int16) + jitter, 0, 255)
        return int(rgb[0]), int(rgb[1]), int(rgb[2]), local_alpha

    if pattern != "unruled":
        if pattern == "graph":
            gap = int(rng.integers(20, 34))
            y_start = baseline_y % gap
            for y in range(y_start, height, gap):
                color = varied_color_and_alpha()
                draw.line((0, y, width, y), fill=color, width=1 if thickness == 1 else 2)
            x_start = int(rng.integers(0, gap))
            for x in range(x_start, width, gap):
                color = varied_color_and_alpha()
                draw.line((x, 0, x, height), fill=color, width=1 if thickness == 1 else 2)
        else:
            phase = baseline_y
            y_positions = list(range(phase, -1, -spacing)) + list(range(phase + spacing, height, spacing))
            for y in y_positions:
                color = varied_color_and_alpha()
                if pattern == "dotted":
                    dot_step = int(rng.integers(6, 12))
                    radius = float(rng.choice([0.7, 0.9, 1.1]))
                    x_offset = int(rng.integers(0, dot_step))
                    for x in range(x_offset, width, dot_step):
                        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
                else:
                    # Slightly shortened/offset rules emulate real notebook printing.
                    x0 = int(rng.integers(0, max(2, width // 35)))
                    x1 = width - int(rng.integers(0, max(2, width // 45)))
                    local_thickness = int(rng.choice([max(1, thickness - 1), thickness, thickness]))
                    draw.line((x0, y, x1, y), fill=color, width=local_thickness)

        if pattern == "red_margin":
            margin_x = int(rng.integers(42, 98))
            red_alpha = int(np.clip(base_alpha + rng.integers(-25, 26), 45, 215))
            red = (205, int(rng.integers(105, 158)), int(rng.integers(112, 166)), red_alpha)
            draw.line((margin_x, 0, margin_x, height), fill=red, width=int(rng.choice([1, 1, 2])))

    return overlay, (int(rule_rgb[0]), int(rule_rgb[1]), int(rule_rgb[2])), strength, thickness

def _composite_ink(base: Image.Image, alpha: Image.Image, ink_rgb: tuple[int, int, int], x: int, y: int) -> Image.Image:
    canvas_alpha = Image.new("L", base.size, 0)
    canvas_alpha.paste(alpha, (x, y))
    ink = Image.new("RGB", base.size, ink_rgb)
    return Image.composite(ink, base, canvas_alpha)


def _word_template_background(
    template_path: Path,
    width: int,
    height: int,
    paper: Image.Image,
    rng: np.random.Generator,
) -> tuple[Image.Image, tuple[int, int, int]]:
    """Use a blank Word-exported page image as a ruling overlay.

    The dominant template colour is treated as paper. Deviations from that
    colour become the ruling overlay, while the generated paper texture is
    shared by input and target. Supply blank pages only (no handwriting/text).
    """
    with Image.open(template_path) as source:
        template = source.convert("RGB")

    scale = width / max(template.width, 1)
    resized_h = max(height, int(round(template.height * scale)))
    template = template.resize((width, resized_h), Image.Resampling.LANCZOS)
    max_y = max(0, template.height - height)
    y0 = int(rng.integers(0, max_y + 1)) if max_y else 0
    crop = template.crop((0, y0, width, y0 + height))

    template_arr = np.asarray(crop, dtype=np.float32)
    # The median estimates the dominant blank-paper colour in a mostly blank
    # Word page. It is intentionally robust to thin lines occupying few pixels.
    paper_rgb = np.median(template_arr.reshape(-1, 3), axis=0)
    deviation = template_arr - paper_rgb[None, None, :]
    distance = np.sqrt(np.sum(deviation * deviation, axis=2))
    rule_alpha = np.clip((distance - 7.0) / 23.0, 0.0, 1.0)
    # Very faint exported rules still contribute at low opacity.
    rule_alpha = np.maximum(rule_alpha, np.clip((distance - 3.0) / 28.0, 0.0, 0.35))

    paper_arr = np.asarray(paper, dtype=np.float32)
    composed = paper_arr * (1.0 - rule_alpha[:, :, None]) + template_arr * rule_alpha[:, :, None]
    composed = np.uint8(np.clip(composed, 0, 255))

    # Estimate the template's dominant non-paper colour for manifest display.
    line_pixels = template_arr[distance > 12.0]
    if line_pixels.size:
        rule_rgb_arr = np.median(line_pixels, axis=0)
    else:
        rule_rgb_arr = paper_rgb
    rule_rgb = tuple(int(v) for v in np.clip(rule_rgb_arr, 0, 255))
    return Image.fromarray(composed, mode="RGB"), rule_rgb


def generate_pair(
    source_image: Path,
    rng: np.random.Generator,
    canvas_height: int = 160,
    word_templates: list[Path] | None = None,
) -> tuple[Image.Image, Image.Image, PairMetadata]:
    """Return (ruled_input, clean_target, metadata)."""
    ink_alpha = extract_ink_alpha(source_image)
    target_ink_height = int(rng.integers(43, 59))
    scale = target_ink_height / max(ink_alpha.height, 1)
    new_width = max(1, int(round(ink_alpha.width * scale)))
    ink_alpha = ink_alpha.resize((new_width, target_ink_height), Image.Resampling.LANCZOS)

    margin_x = int(rng.integers(32, 57))
    canvas_width = max(512, new_width + margin_x + int(rng.integers(32, 58)))
    y = (canvas_height - target_ink_height) // 2 + int(rng.integers(-7, 8))
    y = max(8, min(canvas_height - target_ink_height - 8, y))
    x = margin_x

    paper = _make_paper(canvas_width, canvas_height, rng)
    ink_rgb = INK_PALETTE[int(rng.integers(0, len(INK_PALETTE)))]

    pattern_names = list(PATTERN_WEIGHTS.keys())
    probabilities = np.asarray([PATTERN_WEIGHTS[name] for name in pattern_names], dtype=np.float64)
    probabilities /= probabilities.sum()
    pattern = str(rng.choice(pattern_names, p=probabilities))
    spacing = int(rng.integers(22, 44))
    baseline_y = y + int(target_ink_height * rng.uniform(0.78, 0.92))

    template_source = "built_in"
    rule_strength = "medium"
    rule_thickness = 1
    use_word_template = bool(word_templates) and rng.random() < 0.55
    if use_word_template:
        selected_template = word_templates[int(rng.integers(0, len(word_templates)))]
        ruled_background, rule_rgb = _word_template_background(
            selected_template, canvas_width, canvas_height, paper, rng
        )
        pattern = f"word_template:{selected_template.stem}"
        template_source = selected_template.name
    else:
        rule_overlay, rule_rgb, rule_strength, rule_thickness = _draw_rule_pattern(
            canvas_width, canvas_height, pattern, baseline_y, spacing, rng
        )
        ruled_background = _blend_overlay(paper, rule_overlay)

    # Handwriting is composited last, as pen strokes physically sit above
    # notebook ruling. This also creates realistic intersections.
    target = _composite_ink(paper, ink_alpha, ink_rgb, x, y)
    input_image = _composite_ink(ruled_background, ink_alpha, ink_rgb, x, y)

    rotation = float(rng.uniform(-1.4, 1.4))
    if abs(rotation) >= 0.15:
        paper_pixels = np.asarray(paper, dtype=np.uint8).reshape(-1, 3)
        fill = tuple(int(v) for v in np.median(paper_pixels, axis=0))
        target = target.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill)
        input_image = input_image.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill)

    metadata = PairMetadata(
        pattern=pattern,
        ink_rgb=tuple(int(v) for v in ink_rgb),
        rule_rgb=tuple(int(v) for v in rule_rgb),
        rotation_degrees=rotation,
        spacing=spacing,
        template_source=template_source,
        rule_strength=rule_strength,
        rule_thickness=rule_thickness,
    )
    return input_image, target, metadata


def build_contact_sheet(
    rows: list[dict[str, str]],
    dataset_root: Path,
    output_path: Path,
    max_samples: int = 12,
) -> None:
    """Create a visual comparison sheet, input on left and target on right."""
    selected = rows[:max_samples]
    if not selected:
        return

    tile_width = 1160
    tile_height = 190
    sheet = Image.new("RGB", (tile_width, tile_height * len(selected)), (238, 239, 241))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()

    for index, row in enumerate(selected):
        y0 = index * tile_height
        draw.text((12, y0 + 5), f"{row['sample_id']} | {row['pattern']} | {row['split']}", fill=(25, 25, 25), font=font)
        for label, key, x0 in [("INPUT (ruled)", "input_path", 12), ("TARGET (clean)", "target_path", 590)]:
            with Image.open(dataset_root / row[key]) as image:
                preview = image.convert("RGB")
                preview.thumbnail((560, 145), Image.Resampling.LANCZOS)
            draw.text((x0, y0 + 31), label, fill=(40, 40, 40), font=font)
            sheet.paste(preview, (x0, y0 + 54))
        draw.line((0, y0 + tile_height - 1, tile_width, y0 + tile_height - 1), fill=(190, 190, 190), width=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)

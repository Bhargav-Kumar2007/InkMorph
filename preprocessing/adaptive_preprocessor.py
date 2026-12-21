from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .image_io import load_rgb


def _odd(value: int) -> int:
    return value if value % 2 else value + 1


def _estimate_skew(gray: np.ndarray) -> tuple[float, int]:
    """Estimate page rotation from long, near-horizontal image structures."""
    height, width = gray.shape
    edges = cv2.Canny(gray, 45, 130, apertureSize=3)
    min_length = max(80, int(width * 0.20))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 1800.0,
        threshold=max(35, int(min(height, width) * 0.07)),
        minLineLength=min_length,
        maxLineGap=max(12, int(width * 0.018)),
    )
    if lines is None:
        return 0.0, 0

    # OpenCV builds may return either (N, 1, 4) or (N, 4). Normalize
    # both forms before iterating; direct ``lines[:, 0, :]`` indexing breaks
    # when the installed build returns the two-dimensional representation.
    segments = np.asarray(lines, dtype=np.int32).reshape(-1, 4)

    candidates: list[tuple[float, float]] = []
    for segment in segments:
        x1, y1, x2, y2 = map(int, segment)
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length < min_length:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle) <= 12.0:
            candidates.append((angle, length))

    if not candidates:
        return 0.0, 0
    angles = np.asarray([item[0] for item in candidates], dtype=np.float32)
    weights = np.asarray([item[1] for item in candidates], dtype=np.float32)
    order = np.argsort(angles)
    angles, weights = angles[order], weights[order]
    cumulative = np.cumsum(weights)
    median_index = int(np.searchsorted(cumulative, cumulative[-1] / 2.0))
    return float(angles[min(median_index, len(angles) - 1)]), len(candidates)


def _rotate_image(rgb: np.ndarray, angle: float) -> np.ndarray:
    height, width = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
    return cv2.warpAffine(
        rgb,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(245, 245, 242),
    )


def _normalize_illumination(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten slow illumination changes while retaining narrow strokes/rules."""
    height, width = gray.shape
    sigma = max(15.0, min(height, width) / 18.0)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    background = np.maximum(background, 1)
    normalized = cv2.divide(gray, background, scale=235)
    return np.clip(normalized, 0, 255).astype(np.uint8), background


def _extract_long_lines(binary: np.ndarray, orientation: str) -> tuple[np.ndarray, int]:
    height, width = binary.shape
    if orientation == "horizontal":
        length = max(45, int(width * 0.18))
        bridge = max(5, int(width * 0.012))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (bridge, 1))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))
        max_thickness = max(5, int(height * 0.012))
    else:
        length = max(45, int(height * 0.18))
        bridge = max(5, int(height * 0.012))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, bridge))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, length))
        max_thickness = max(5, int(width * 0.012))

    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    selected = np.zeros_like(binary)
    selected_count = 0

    for label in range(1, count):
        x, y, box_width, box_height, area = map(int, stats[label])
        if orientation == "horizontal":
            long_side, thin_side = box_width, box_height
            min_length = max(45, int(width * 0.18))
        else:
            long_side, thin_side = box_height, box_width
            min_length = max(45, int(height * 0.18))
        aspect = long_side / max(1, thin_side)
        if long_side >= min_length and thin_side <= max_thickness and aspect >= 10.0 and area >= min_length:
            selected[labels == label] = 255
            selected_count += 1

    # Slight expansion catches the physical thickness of faint rules. Ink protection
    # is applied later, so this mask is a proposal rather than a final deletion mask.
    if orientation == "horizontal":
        selected = cv2.dilate(selected, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
    else:
        selected = cv2.dilate(selected, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1)
    return selected, selected_count


def _adaptive_axis_removal(
    rgb: np.ndarray,
    normalized_gray: np.ndarray,
    candidates: np.ndarray,
    orientation: str,
) -> tuple[np.ndarray, np.ndarray, list[float], int, dict]:
    """Select rule-like pixels while protecting locally darker or different-colour ink.

    For every candidate row/column, the dominant local RGB colour approximates
    the notebook rule. Pixels that are strong colour outliers from that local
    rule estimate are protected as possible pen strokes. A lower-tail luminance
    threshold separately protects darker ballpoint/gel strokes, including black
    or low-saturation ink. This deliberately prefers leaving an ambiguous rule
    fragment over deleting handwriting.
    """
    height, width = normalized_gray.shape
    removal = np.zeros_like(candidates)
    protection = np.zeros_like(candidates)
    thresholds: list[float] = []
    color_thresholds: list[float] = []
    processed = 0
    dark_protected_count = 0
    color_protected_count = 0

    if orientation == "horizontal":
        line_count = height
        get_indices = lambda index: np.flatnonzero(candidates[index, :] > 0)
        get_gray = lambda index, indices: normalized_gray[index, indices]
        get_rgb = lambda index, indices: rgb[index, indices, :]
        write = lambda target, index, indices, selected: target.__setitem__((index, indices[selected]), 255)
        minimum_samples = max(12, int(width * 0.04))
    else:
        line_count = width
        get_indices = lambda index: np.flatnonzero(candidates[:, index] > 0)
        get_gray = lambda index, indices: normalized_gray[indices, index]
        get_rgb = lambda index, indices: rgb[indices, index, :]
        write = lambda target, index, indices, selected: target.__setitem__((indices[selected], index), 255)
        minimum_samples = max(12, int(height * 0.04))

    for index in range(line_count):
        positions = get_indices(index)
        if positions.size < minimum_samples:
            continue

        values = get_gray(index, positions).astype(np.float32)
        colours = get_rgb(index, positions).astype(np.float32)

        # The 30th percentile is a robust local darkness boundary: the darkest
        # part of a candidate line is held back as possible handwriting.
        # A floor prevents dark printed rules from being treated as removable.
        dark_threshold = max(118.0, float(np.percentile(values, 30)))
        if float(np.median(values)) < 105.0:
            # A mostly dark candidate could be handwriting or a dark printed
            # rule. Do not auto-remove this row/column.
            continue

        # Estimate the dominant rule colour with a channel-wise median. Ink
        # crossing the line is normally a minority and becomes a colour outlier.
        rule_colour = np.median(colours, axis=0)
        colour_distance = np.sqrt(np.mean(np.square(colours - rule_colour[None, :]), axis=1))
        distance_q70 = float(np.percentile(colour_distance, 70))
        colour_threshold = max(18.0, distance_q70 * 0.70)

        protect_dark = values < dark_threshold
        protect_colour = colour_distance > colour_threshold
        protect = protect_dark | protect_colour
        selected_remove = (~protect) & (values >= dark_threshold)

        if np.any(protect):
            write(protection, index, positions, protect)
        if np.any(selected_remove):
            write(removal, index, positions, selected_remove)

        dark_protected_count += int(np.count_nonzero(protect_dark))
        color_protected_count += int(np.count_nonzero(protect_colour & ~protect_dark))
        thresholds.append(dark_threshold)
        color_thresholds.append(colour_threshold)
        processed += 1

    return removal, protection, thresholds, processed, {
        "color_distance_threshold_min": round(float(min(color_thresholds)), 2) if color_thresholds else None,
        "color_distance_threshold_median": round(float(np.median(color_thresholds)), 2) if color_thresholds else None,
        "color_distance_threshold_max": round(float(max(color_thresholds)), 2) if color_thresholds else None,
        "dark_protected_pixels": int(dark_protected_count),
        "color_protected_pixels": int(color_protected_count),
    }


def _safe_removal_mask(
    rgb: np.ndarray,
    normalized_gray: np.ndarray,
    horizontal_candidates: np.ndarray,
    vertical_candidates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build an auditable rule-removal mask and a separate ink-protection mask."""
    h_remove, h_protect, h_thresholds, h_rows, h_stats = _adaptive_axis_removal(
        rgb, normalized_gray, horizontal_candidates, "horizontal"
    )
    v_remove, v_protect, v_thresholds, v_columns, v_stats = _adaptive_axis_removal(
        rgb, normalized_gray, vertical_candidates, "vertical"
    )

    remove = cv2.bitwise_or(h_remove, v_remove)
    protection = cv2.bitwise_or(h_protect, v_protect)
    candidates = cv2.bitwise_or(horizontal_candidates, vertical_candidates)
    # A pixel cannot simultaneously be protected and removed. Protection wins.
    remove[protection > 0] = 0

    candidate_count = int(cv2.countNonZero(candidates))
    removed = int(cv2.countNonZero(remove))
    protected = int(cv2.countNonZero(protection))
    removal_fraction = removed / max(1, candidate_count)
    all_thresholds = h_thresholds + v_thresholds

    if candidate_count < 20 or not all_thresholds:
        confidence = "low"
        reason = "No sufficiently long candidate rows/columns passed the local checks; no automatic removal is recommended."
        remove[:] = 0
    elif removal_fraction < 0.08:
        confidence = "low"
        reason = "Very few pixels could be distinguished confidently from possible handwriting; retain the original."
        remove[:] = 0
    else:
        confidence = "medium"
        reason = (
            "Local dominant rule colour and lower-tail luminance were used to protect likely pen strokes. "
            "Ambiguous intersections remain protected; inspect the ink-protection and removal previews."
        )

    # Report the final mask counts after any confidence-based fail-safe reset.
    removed = int(cv2.countNonZero(remove))
    removal_fraction = removed / max(1, candidate_count)

    return remove, protection, {
        "confidence": confidence,
        "reason": reason,
        "threshold_method": "local_rule_colour_outlier_plus_luminance_q30",
        "dark_threshold_min": round(float(min(all_thresholds)), 2) if all_thresholds else None,
        "dark_threshold_median": round(float(np.median(all_thresholds)), 2) if all_thresholds else None,
        "dark_threshold_max": round(float(max(all_thresholds)), 2) if all_thresholds else None,
        "horizontal_rows_processed": int(h_rows),
        "vertical_columns_processed": int(v_columns),
        "removal_fraction_of_candidates": round(removal_fraction, 4),
        "protection_fraction_of_candidates": round(protected / max(1, candidate_count), 4),
        "candidate_pixels": candidate_count,
        "removed_pixels": removed,
        "protected_pixels": protected,
        "horizontal_protection": h_stats,
        "vertical_protection": v_stats,
    }

def _make_overlay(rgb: np.ndarray, candidate_mask: np.ndarray, removal_mask: np.ndarray) -> np.ndarray:
    overlay = rgb.copy()
    candidate = candidate_mask > 0
    removal = removal_mask > 0
    # Yellow = detected long-rule candidates; red = pixels the conservative
    # preview would inpaint. Kept separate so the user can audit both stages.
    overlay[candidate] = (0.65 * overlay[candidate] + 0.35 * np.array([255, 220, 0])).astype(np.uint8)
    overlay[removal] = (0.45 * overlay[removal] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
    return overlay


def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "handwriting_page"


def process_page(image_path: Path, output_root: Path) -> dict:
    """Create auditable, non-destructive Stage 2 previews for one page.

    The original is never modified. Candidate cleanup is a preview only and is
    not written back into raw/ or the user's training dataset.
    """
    image_path = Path(image_path).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    rgb_original = np.asarray(load_rgb(image_path))
    height_original, width_original = rgb_original.shape[:2]

    original_gray = cv2.cvtColor(rgb_original, cv2.COLOR_RGB2GRAY)
    skew_angle, skew_line_count = _estimate_skew(original_gray)
    # Refuse large rotations: they are more likely to be a wrong geometry estimate.
    applied_angle = skew_angle if abs(skew_angle) <= 7.0 and skew_line_count >= 2 else 0.0
    rgb = _rotate_image(rgb_original, applied_angle) if abs(applied_angle) >= 0.25 else rgb_original.copy()

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    normalized, background = _normalize_illumination(gray)
    height, width = gray.shape
    block_size = _odd(max(21, min(61, min(height, width) // 18)))
    binary = cv2.adaptiveThreshold(
        normalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        9,
    )

    horizontal_mask, horizontal_count = _extract_long_lines(binary, "horizontal")
    vertical_mask, vertical_count = _extract_long_lines(binary, "vertical")
    candidate_mask = cv2.bitwise_or(horizontal_mask, vertical_mask)
    removal_mask, ink_protection_mask, removal_info = _safe_removal_mask(
        rgb, normalized, horizontal_mask, vertical_mask
    )

    # Inpaint the deskewed RGB source, not the grayscale analysis image. This
    # preserves blue/black/coloured pen ink in the review candidate. Illumination
    # normalization remains a separate grayscale diagnostic preview.
    if cv2.countNonZero(removal_mask):
        cleaned_rgb = cv2.inpaint(rgb, removal_mask, 3, cv2.INPAINT_TELEA)
    else:
        cleaned_rgb = rgb.copy()

    overlay = _make_overlay(rgb, candidate_mask, removal_mask)
    candidate_percent = 100.0 * cv2.countNonZero(candidate_mask) / max(1, height * width)
    removal_percent = 100.0 * cv2.countNonZero(removal_mask) / max(1, height * width)

    output_dir = output_root / _safe_stem(image_path.name)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "Original": image_path,
        "Deskewed": output_dir / "01_deskewed.png",
        "Normalized": output_dir / "02_illumination_normalized.png",
        "Rule candidates": output_dir / "03_rule_candidates.png",
        "Detection overlay": output_dir / "04_detection_overlay.png",
        "Ink protection mask": output_dir / "05_ink_protection_mask.png",
        "Removal mask": output_dir / "06_conservative_removal_mask.png",
        "Cleaned candidate": output_dir / "07_cleaned_candidate_preview.png",
    }

    Image.fromarray(rgb).save(output_paths["Deskewed"])
    Image.fromarray(normalized).save(output_paths["Normalized"])
    Image.fromarray(candidate_mask).save(output_paths["Rule candidates"])
    Image.fromarray(overlay).save(output_paths["Detection overlay"])
    Image.fromarray(ink_protection_mask).save(output_paths["Ink protection mask"])
    Image.fromarray(removal_mask).save(output_paths["Removal mask"])
    Image.fromarray(cleaned_rgb).save(output_paths["Cleaned candidate"])

    diagnostics = {
        "filename": image_path.name,
        "source_path": str(image_path),
        "original_width_px": int(width_original),
        "original_height_px": int(height_original),
        "processed_width_px": int(width),
        "processed_height_px": int(height),
        "estimated_skew_degrees": round(skew_angle, 3),
        "skew_line_segments": int(skew_line_count),
        "applied_deskew_degrees": round(applied_angle, 3),
        "adaptive_threshold_block_size": int(block_size),
        "horizontal_rule_components": int(horizontal_count),
        "vertical_rule_components": int(vertical_count),
        "rule_candidate_pixels": int(cv2.countNonZero(candidate_mask)),
        "rule_candidate_percent_of_page": round(candidate_percent, 4),
        "ink_protection_pixels": int(cv2.countNonZero(ink_protection_mask)),
        "ink_protection_percent_of_page": round(100.0 * cv2.countNonZero(ink_protection_mask) / max(1, height * width), 4),
        "conservative_removal_pixels": int(cv2.countNonZero(removal_mask)),
        "conservative_removal_percent_of_page": round(removal_percent, 4),
        "removal_assessment": removal_info,
        "cleaned_candidate_preserves_color": True,
        "removal_method": removal_info.get("threshold_method", "none"),
        "warning": (
            "This is a candidate preview, not ground truth. Inspect the yellow rule-candidate overlay "
            "and the separate ink-protection mask before using cleaned output. The cleaned candidate preserves RGB "
            "colour. Same-colour, same-intensity ink/rule overlaps may remain ambiguous and require visual review. "
            "The original is unchanged."
        ),
    }
    diagnostics_path = output_dir / "diagnostics.json"
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    output_paths["Diagnostics"] = diagnostics_path

    return {
        "diagnostics": diagnostics,
        "output_dir": output_dir,
        "output_paths": output_paths,
    }

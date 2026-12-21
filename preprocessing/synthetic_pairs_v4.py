"""V4.1 paired synthetic camera capture with strictly shared transforms.

Builds on the existing preprocessing.synthetic_pairs generator. The ruled
input and clean target receive the exact same sampled illumination field,
shadow, paper mottling, sensor noise, affine warp, blur, and JPEG settings.
Only the ruling differs between the paired images.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from preprocessing.synthetic_pairs import (
    PairMetadata as BasePairMetadata,
    generate_pair as generate_base_pair,
)


@dataclass
class PairMetadataV4(BasePairMetadata):
    capture_profile: str = "neutral"
    exposure: float = 1.0
    shadow_strength: float = 0.0
    noise_std: float = 0.0
    blur_radius: float = 0.0
    jpeg_quality: int = 95
    affine_shear_x: float = 0.0
    affine_shear_y: float = 0.0


def _affine_pair(
    image: Image.Image,
    shear_x: float,
    shear_y: float,
    translate_x: float,
    translate_y: float,
) -> Image.Image:
    width, height = image.size
    fill = tuple(
        int(v) for v in np.median(
            np.asarray(image.convert("RGB")).reshape(-1, 3), axis=0
        )
    )
    coefficients = (
        1.0, shear_x, translate_x,
        shear_y, 1.0, translate_y,
    )
    return image.transform(
        (width, height),
        Image.Transform.AFFINE,
        coefficients,
        resample=Image.Resampling.BICUBIC,
        fillcolor=fill,
    )


def _low_frequency_field(
    width: int,
    height: int,
    rng: np.random.Generator,
    amplitude: float,
) -> np.ndarray:
    small_w = max(4, min(24, width // 24))
    small_h = max(4, min(16, height // 12))
    coarse = rng.normal(0.0, 1.0, size=(small_h, small_w))
    coarse -= coarse.mean()
    scale = max(float(coarse.std()), 1e-6)
    coarse = np.clip(coarse / scale, -2.5, 2.5) * amplitude
    coarse_img = Image.fromarray(
        np.uint8(np.clip(coarse + 128.0, 0, 255)), mode="L"
    )
    resized = coarse_img.resize((width, height), Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float32) - 128.0


def _capture_parameters(rng: np.random.Generator) -> dict:
    profiles = [
        ("indoor_warm", (0.96, 1.00, 1.04)),
        ("cool_daylight", (0.96, 1.00, 1.06)),
        ("neutral_phone", (1.00, 1.00, 1.00)),
        ("warm_shadow", (1.04, 1.00, 0.95)),
        ("dim_indoor", (1.02, 1.00, 0.96)),
    ]
    profile, gains = profiles[int(rng.integers(0, len(profiles)))]
    return {
        "profile": profile,
        "gains": np.asarray(gains, dtype=np.float32),
        "exposure": float(rng.uniform(0.68, 1.04)),
        "shadow_strength": (
            float(rng.uniform(0.0, 0.30)) if rng.random() < 0.68 else 0.0
        ),
        "noise_std": float(rng.uniform(0.7, 3.0)),
        "blur_radius": float(rng.choice([0.0, 0.0, 0.18, 0.30, 0.45, 0.60])),
        "jpeg_quality": int(rng.integers(77, 97)),
        "shear_x": float(rng.uniform(-0.007, 0.007)),
        "shear_y": float(rng.uniform(-0.003, 0.003)),
        "translate_x": float(rng.uniform(-1.5, 1.5)),
        "translate_y": float(rng.uniform(-1.0, 1.0)),
        # Shared field seeds sampled once for the pair.
        "illum_x_slope": float(rng.uniform(-0.10, 0.10)),
        "illum_y_slope": float(rng.uniform(-0.13, 0.13)),
        "shadow_cx": float(rng.uniform(-0.9, 0.9)),
        "shadow_cy": float(rng.uniform(-0.9, 0.9)),
        "shadow_angle": float(rng.uniform(-0.8, 0.8)),
        "shadow_sx": float(rng.uniform(0.28, 0.85)),
        "shadow_sy": float(rng.uniform(0.35, 1.15)),
        "mottling_amplitude": float(rng.uniform(0.5, 2.8)),
    }


def _build_shared_capture_fields(
    width: int,
    height: int,
    params: dict,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Sample camera fields exactly once for both members of one pair."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = (xx / max(width - 1, 1)) * 2.0 - 1.0
    yn = (yy / max(height - 1, 1)) * 2.0 - 1.0

    illum = (
        1.0
        + xn * params["illum_x_slope"]
        + yn * params["illum_y_slope"]
    )

    shadow_strength = float(params["shadow_strength"])
    if shadow_strength > 0:
        cx, cy = params["shadow_cx"], params["shadow_cy"]
        angle = params["shadow_angle"]
        ca, sa = np.cos(angle), np.sin(angle)
        xr = (xn - cx) * ca + (yn - cy) * sa
        yr = -(xn - cx) * sa + (yn - cy) * ca
        sx, sy = params["shadow_sx"], params["shadow_sy"]
        shadow = np.exp(-0.5 * ((xr / sx) ** 2 + (yr / sy) ** 2))
        illum *= 1.0 - shadow_strength * shadow

    illum = np.clip(illum, 0.48, 1.16)
    texture = _low_frequency_field(
        width, height, rng, amplitude=params["mottling_amplitude"]
    )
    noise = rng.normal(
        0.0, params["noise_std"], size=(height, width, 3)
    ).astype(np.float32)

    return {
        "illum": illum.astype(np.float32),
        "texture": texture.astype(np.float32),
        "noise": noise,
    }


def _apply_camera_capture(
    image: Image.Image,
    params: dict,
    fields: dict[str, np.ndarray],
) -> Image.Image:
    """Apply one already-sampled capture transform to one RGB image."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    if rgb.shape[:2] != fields["illum"].shape:
        raise ValueError(
            f"Image shape {rgb.shape[:2]} does not match shared camera field "
            f"{fields['illum'].shape}"
        )

    result = (
        rgb
        * fields["illum"][:, :, None]
        * float(params["exposure"])
        * params["gains"][None, None, :]
    )
    result += fields["texture"][:, :, None]
    result += fields["noise"]
    result = np.uint8(np.clip(result, 0, 255))
    captured = Image.fromarray(result, mode="RGB")

    captured = _affine_pair(
        captured,
        float(params["shear_x"]),
        float(params["shear_y"]),
        float(params["translate_x"]),
        float(params["translate_y"]),
    )
    blur_radius = float(params["blur_radius"])
    if blur_radius > 0:
        captured = captured.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # Both pair members use the same JPEG quality and processing path.
    from io import BytesIO
    buffer = BytesIO()
    captured.save(buffer, format="JPEG", quality=int(params["jpeg_quality"]))
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def generate_pair(
    source_image: Path,
    rng: np.random.Generator,
    canvas_height: int = 160,
    word_templates: list[Path] | None = None,
) -> tuple[Image.Image, Image.Image, PairMetadataV4]:
    """Return paired camera-degraded ruled input and clean target."""
    base_input, base_target, base_meta = generate_base_pair(
        source_image,
        rng,
        canvas_height=canvas_height,
        word_templates=word_templates,
    )
    if base_input.size != base_target.size:
        raise ValueError("Base generator returned mismatched pair dimensions.")

    params = _capture_parameters(rng)
    # Critical v4.1 correction: sample all spatial camera fields once.
    shared_fields = _build_shared_capture_fields(
        base_input.width, base_input.height, params, rng
    )
    captured_input = _apply_camera_capture(base_input, params, shared_fields)
    captured_target = _apply_camera_capture(base_target, params, shared_fields)

    meta = PairMetadataV4(
        **asdict(base_meta),
        capture_profile=str(params["profile"]),
        exposure=float(params["exposure"]),
        shadow_strength=float(params["shadow_strength"]),
        noise_std=float(params["noise_std"]),
        blur_radius=float(params["blur_radius"]),
        jpeg_quality=int(params["jpeg_quality"]),
        affine_shear_x=float(params["shear_x"]),
        affine_shear_y=float(params["shear_y"]),
    )
    return captured_input, captured_target, meta

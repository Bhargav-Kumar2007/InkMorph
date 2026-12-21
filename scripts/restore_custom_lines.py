"""Run the trained InkMorph restoration U-Net on custom RGB line crops.

Inputs are original-colour crops. The model receives RGB float tensors in [0, 1],
resized to the 128 px training height and processed with overlapping 256 px tiles.
Original inputs are never modified.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "checkpoints/restoration_unet_v1/best.pt"
DEFAULT_INPUT = ROOT / "data/custom_writer/processed/lines"
DEFAULT_OUTPUT = ROOT / "data/custom_writer/restored/lines"
DEFAULT_PREVIEW = ROOT / "data/custom_writer/restored/previews"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restore notebook ruling from custom handwriting line crops."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW)
    parser.add_argument("--patch-height", type=int, default=128)
    parser.add_argument("--patch-width", type=int, default=256)
    parser.add_argument("--stride", type=int, default=192)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but PyTorch reports CUDA unavailable.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Import from the project root so this script works when run from PowerShell.
    sys.path.insert(0, str(ROOT))
    from models.handwriting_restoration_unet import HandwritingRestorationUNet

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict")
    if state is None:
        raise KeyError("Checkpoint does not contain 'model_state_dict'.")

    saved_model_config = checkpoint.get("model_config") or {}
    constructor_keys = set(inspect.signature(HandwritingRestorationUNet.__init__).parameters)
    constructor_keys.discard("self")
    model_config = {
        key: value for key, value in saved_model_config.items()
        if key in constructor_keys
    }
    training_config = checkpoint.get("config") or {}
    model_config.setdefault("base_channels", int(training_config.get("base_channels", 24)))

    model = HandwritingRestorationUNet(**model_config)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    print("Checkpoint:", checkpoint_path)
    print("Checkpoint epoch:", checkpoint.get("epoch", "unknown"))
    print("Model config:", model_config)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
    return model


def tile_starts(width: int, patch_width: int, stride: int) -> list[int]:
    if width <= patch_width:
        return [0]
    last = width - patch_width
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def make_overlap_weights(valid_width: int, left_overlap: int, right_overlap: int) -> np.ndarray:
    weights = np.ones(valid_width, dtype=np.float32)
    if left_overlap > 0:
        n = min(left_overlap, valid_width)
        weights[:n] = np.linspace(1.0 / (n + 1), n / (n + 1), n, dtype=np.float32)
    if right_overlap > 0:
        n = min(right_overlap, valid_width)
        ramp = np.linspace(1.0 / (n + 1), n / (n + 1), n, dtype=np.float32)
        weights[-n:] = ramp[::-1]
    return weights


def restore_one(
    image: Image.Image,
    model: torch.nn.Module,
    device: torch.device,
    patch_height: int,
    patch_width: int,
    stride: int,
) -> Image.Image:
    original = ImageOps.exif_transpose(image).convert("RGB")
    original_size = original.size
    original_width, original_height = original.size

    resized_width = max(1, round(original_width * patch_height / original_height))
    resized = original.resize((resized_width, patch_height), Image.Resampling.LANCZOS)
    starts = tile_starts(resized_width, patch_width, stride)

    accumulated = np.zeros((3, patch_height, resized_width), dtype=np.float32)
    accumulated_weights = np.zeros((1, 1, resized_width), dtype=np.float32)

    for index, start in enumerate(starts):
        end = min(start + patch_width, resized_width)
        valid_width = end - start
        tile = Image.new("RGB", (patch_width, patch_height), (255, 255, 255))
        tile.paste(resized.crop((start, 0, end, patch_height)), (0, 0))

        array = np.asarray(tile, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.inference_mode():
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    prediction = model(tensor)
            else:
                prediction = model(tensor)

        prediction_array = prediction[0].float().clamp_(0.0, 1.0).cpu().numpy()
        previous_end = starts[index - 1] + patch_width if index > 0 else start
        next_start = starts[index + 1] if index + 1 < len(starts) else end
        left_overlap = max(0, previous_end - start) if index > 0 else 0
        right_overlap = max(0, end - next_start) if index + 1 < len(starts) else 0
        weights = make_overlap_weights(valid_width, left_overlap, right_overlap)

        accumulated[:, :, start:end] += prediction_array[:, :, :valid_width] * weights[None, None, :]
        accumulated_weights[:, :, start:end] += weights[None, None, :]

    restored_array = accumulated / np.maximum(accumulated_weights, 1e-8)
    restored_array = np.clip(restored_array * 255.0, 0, 255).astype(np.uint8)
    restored_resized = Image.fromarray(np.transpose(restored_array, (1, 2, 0)), mode="RGB")

    # Return to the crop's original dimensions for convenient visual comparison.
    return restored_resized.resize(original_size, Image.Resampling.LANCZOS)


def create_comparison_sheet(records: list[dict], output_path: Path) -> None:
    if not records:
        return
    column_width = 720
    image_height = 112
    row_height = 148
    margin = 18
    label_height = 22
    sheet_width = margin * 2 + column_width * 2 + 24
    sheet_height = margin * 2 + row_height * len(records)
    sheet = Image.new("RGB", (sheet_width, sheet_height), "white")
    draw = ImageDraw.Draw(sheet)

    draw.text((margin, margin), "ORIGINAL INPUT", fill=(20, 20, 20))
    draw.text((margin + column_width + 24, margin), "U-NET RESTORED", fill=(20, 20, 20))

    for index, record in enumerate(records):
        y = margin + label_height + index * row_height
        draw.text((margin, y), record["name"], fill=(30, 30, 30))
        try:
            with Image.open(record["input"]) as im:
                before = ImageOps.exif_transpose(im).convert("RGB")
            with Image.open(record["output"]) as im:
                after = ImageOps.exif_transpose(im).convert("RGB")
            before.thumbnail((column_width, image_height), Image.Resampling.LANCZOS)
            after.thumbnail((column_width, image_height), Image.Resampling.LANCZOS)
            sheet.paste(before, (margin, y + 22))
            sheet.paste(after, (margin + column_width + 24, y + 22))
        except Exception as exc:  # preview failure should not invalidate restored files
            draw.text((margin, y + 24), f"Preview error: {exc}", fill=(180, 0, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def main() -> None:
    args = parse_args()
    if args.patch_height % 16 != 0 or args.patch_width % 16 != 0:
        raise ValueError("Patch height and width should be multiples of 16 for this U-Net.")
    if not 1 <= args.stride <= args.patch_width:
        raise ValueError("Stride must be between 1 and patch width.")

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    preview_dir = args.preview_dir.resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    files = sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    )
    if not files:
        raise RuntimeError(f"No image files found in {input_dir}")

    device = choose_device(args.device)
    model = load_model(args.checkpoint.resolve(), device)
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    failures: list[tuple[str, str]] = []
    print(f"Input images: {len(files)}")
    print(f"Patch: {args.patch_height}x{args.patch_width}; stride: {args.stride}")

    for index, input_path in enumerate(files, start=1):
        output_path = output_dir / f"{input_path.stem}.png"
        try:
            with Image.open(input_path) as source:
                source = ImageOps.exif_transpose(source).convert("RGB")
                original_width, original_height = source.size
                restored = restore_one(
                    source, model, device,
                    args.patch_height, args.patch_width, args.stride,
                )
            restored.save(output_path, format="PNG", optimize=True)
            records.append({
                "name": input_path.name,
                "input": str(input_path),
                "output": str(output_path),
                "width": original_width,
                "height": original_height,
                "checkpoint": str(args.checkpoint.resolve()),
            })
            print(f"[{index:02d}/{len(files):02d}] Restored: {input_path.name} ({original_width}x{original_height})")
        except Exception as exc:
            failures.append((input_path.name, str(exc)))
            print(f"[{index:02d}/{len(files):02d}] FAILED: {input_path.name}: {exc}")

    manifest_path = output_dir.parent / "restoration_manifest.csv"
    if records:
        with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        preview_path = preview_dir / "restoration_before_after.png"
        create_comparison_sheet(records, preview_path)
    else:
        preview_path = None

    print("\n" + "=" * 64)
    print("RESTORATION INFERENCE FINISHED")
    print("Successful:", len(records))
    print("Failed:", len(failures))
    print("Restored images:", output_dir)
    print("Manifest:", manifest_path if records else "not created")
    print("Comparison sheet:", preview_path if preview_path else "not created")
    if failures:
        print("\nFailures:")
        for name, reason in failures:
            print(f" - {name}: {reason}")
    print("\nNote: inspect the comparison sheet before using these images for style training.")


if __name__ == "__main__":
    main()

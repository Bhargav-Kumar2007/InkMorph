"""Run the trained InkMorph restoration U-Net directly on full raw pages without splitting.

Original raw pages are never modified. Images are reflect-padded to a multiple of 16
for clean encoder-decoder alignment, processed in a single forward pass on GPU/CPU,
and cropped back to their exact original dimensions.
"""
from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "checkpoints/restoration_unet_v4/best.pt"
DEFAULT_INPUT = ROOT / "data/custom_writer/raw"
DEFAULT_OUTPUT = ROOT / "data/custom_writer/restored_v4_pages"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restore full raw notebook pages directly with the U-Net (no line splitting)."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    sys.path.insert(0, str(ROOT))
    from models.handwriting_restoration_unet import HandwritingRestorationUNet

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict")
    if state is None:
        raise KeyError("Checkpoint does not contain 'model_state_dict'.")

    saved_cfg = checkpoint.get("model_config") or {}
    valid_keys = set(inspect.signature(HandwritingRestorationUNet.__init__).parameters) - {"self"}
    model_cfg = {k: v for k, v in saved_cfg.items() if k in valid_keys}
    train_cfg = checkpoint.get("config") or {}
    model_cfg.setdefault("base_channels", int(train_cfg.get("base_channels", 24)))

    model = HandwritingRestorationUNet(**model_cfg)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    print(f"Loaded {checkpoint_path} (epoch {checkpoint.get('epoch', '?')}) on {device}")
    return model


def restore_full_page(image: Image.Image, model: torch.nn.Module, device: torch.device) -> Image.Image:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    _, _, h, w = tensor.shape
    pad_h = (16 - (h % 16)) % 16
    pad_w = (16 - (w % 16)) % 16
    if pad_h or pad_w:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")

    with torch.inference_mode():
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                pred = model(tensor)
        else:
            pred = model(tensor)

    pred = pred[0, :, :h, :w].float().clamp_(0.0, 1.0).cpu().numpy()
    out_uint8 = np.clip(pred * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.transpose(out_uint8, (1, 2, 0)), mode="RGB")


def save_side_by_side(before: Image.Image, after: Image.Image, out_path: Path) -> None:
    w, h = before.size
    canvas = Image.new("RGB", (w * 2 + 16, h), (255, 255, 255))
    canvas.paste(before, (0, 0))
    canvas.paste(after, (w + 16, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    model = load_model(args.checkpoint, device)

    input_dir = args.input_dir if args.input_dir.is_absolute() else (ROOT / args.input_dir)
    output_dir = args.output_dir if args.output_dir.is_absolute() else (ROOT / args.output_dir)
    preview_dir = output_dir / "previews"
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    pages = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not pages:
        raise FileNotFoundError(f"No images found in {input_dir}")

    for page_path in pages:
        with Image.open(page_path) as im:
            before = ImageOps.exif_transpose(im).convert("RGB")
        after = restore_full_page(before, model, device)
        out_file = output_dir / f"{page_path.stem}.png"
        after.save(out_file)
        save_side_by_side(before, after, preview_dir / f"compare_{page_path.stem}.png")
        diff = float(np.abs(np.asarray(before, dtype=np.float32) - np.asarray(after, dtype=np.float32)).mean())
        print(f"Restored {page_path.name} ({before.width}x{before.height}) -> {out_file.name} | mean_abs_diff={diff:.2f}")


if __name__ == "__main__":
    main()

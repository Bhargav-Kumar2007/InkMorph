"""Download Google Fonts Handwriting TTFs + local Windows handwriting fonts and
build an IAM-compatible synthetic handwriting-font dataset for Generator v3.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.data_loader import CharacterVocabulary

IMAGE_HEIGHT = 64
LOCAL_HANDWRITING_FONTS = [
    "Inkfree.ttf",
    "segoepr.ttf",
    "segoeprb.ttf",
    "segoesc.ttf",
    "segoescb.ttf",
    "mvboli.ttf",
    "comic.ttf",
    "comici.ttf",
]


def fetch_google_handwriting_families() -> list[str]:
    url = "https://fonts.google.com/metadata/fonts"
    raw = urllib.request.urlopen(url, timeout=20).read().decode("utf-8")
    raw = raw[raw.index("{") :]
    data = json.loads(raw)
    families = [
        f["family"]
        for f in data.get("familyMetadataList", [])
        if f.get("category") == "Handwriting"
    ]
    return sorted(set(families))


def download_one_font(family: str, out_dir: Path) -> Path | None:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", family).strip("_")
    out_path = out_dir / f"{safe}.ttf"
    if out_path.is_file() and out_path.stat().st_size > 4096:
        return out_path
    try:
        q = urllib.parse.quote_plus(family)
        css_url = f"https://fonts.googleapis.com/css2?family={q}"
        css = urllib.request.urlopen(css_url, timeout=15).read().decode("utf-8")
        urls = re.findall(r"url\((https://[^)]+\.(?:ttf|otf))\)", css)
        if not urls:
            return None
        ttf_bytes = urllib.request.urlopen(urls[0], timeout=20).read()
        if len(ttf_bytes) < 4096:
            return None
        out_path.write_bytes(ttf_bytes)
        return out_path
    except Exception:
        return None


def is_valid_english_font(font_path: Path) -> bool:
    try:
        font = ImageFont.truetype(str(font_path), 36)
        # Check that uppercase, lowercase, and digits render distinct non-empty glyphs
        samples = []
        for s in ("Hello World", "Quick brown fox 123", "abcdefg"):
            im = Image.new("L", (400, 64), 255)
            d = ImageDraw.Draw(im)
            d.text((10, 10), s, font=font, fill=0)
            arr = np.asarray(im)
            if (arr < 200).sum() < 80:
                return False
            samples.append(arr)
        # Reject symbol fonts where different strings render identical boxes
        if np.array_equal(samples[0], samples[2]):
            return False
        return True
    except Exception:
        return False


def render_handwriting_line(
    font_path: Path,
    text: str,
    rng: np.random.Generator,
    writer_shear: float,
    writer_size: int,
) -> np.ndarray | None:
    try:
        size = int(np.clip(writer_size + rng.integers(-2, 3), 28, 46))
        font = ImageFont.truetype(str(font_path), size)
        dummy = Image.new("L", (10, 10), 255)
        bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
        tw = max(40, bbox[2] - bbox[0])
        th = max(32, bbox[3] - bbox[1])

        pad_x = 24
        pad_y = 20
        cw = tw + pad_x * 2
        ch = max(IMAGE_HEIGHT + 16, th + pad_y * 2)
        canvas = Image.new("L", (cw, ch), 255)
        draw = ImageDraw.Draw(canvas)

        ink_val = int(rng.integers(15, 65))
        draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, font=font, fill=ink_val)
        arr = np.asarray(canvas, dtype=np.uint8)

        # Apply writer slant (horizontal shear) + slight per-line jitter
        shear = writer_shear + float(rng.uniform(-0.03, 0.03))
        m_shear = np.float32([[1.0, shear, -shear * ch * 0.5], [0.0, 1.0, 0.0]])
        arr = cv2.warpAffine(arr, m_shear, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=255)

        # Apply gentle baseline wave across the line
        amp = float(rng.uniform(0.5, 2.2))
        freq = float(rng.uniform(1.0, 2.5))
        phase = float(rng.uniform(0, 2 * math.pi))
        xs = np.arange(cw, dtype=np.float32)
        ys = np.arange(ch, dtype=np.float32)
        map_x = np.broadcast_to(xs[None, :], (ch, cw)).copy()
        shift_y = amp * np.sin(2.0 * math.pi * freq * xs / max(1, cw) + phase)
        map_y = (ys[:, None] + shift_y[None, :]).astype(np.float32)
        arr = cv2.remap(arr, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=255)

        # Optional mild blur / pen softness
        if rng.random() < 0.5:
            arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=float(rng.uniform(0.3, 0.65)))

        # Tight vertical crop around ink and resize to IMAGE_HEIGHT = 64
        ink_mask = arr < 235
        if ink_mask.sum() < 50:
            return None
        ys_idx, xs_idx = np.where(ink_mask)
        y1 = max(0, int(ys_idx.min()) - 6)
        y2 = min(ch, int(ys_idx.max()) + 7)
        x1 = max(0, int(xs_idx.min()) - 8)
        x2 = min(cw, int(xs_idx.max()) + 9)
        cropped = arr[y1:y2, x1:x2]
        if cropped.shape[0] < 8 or cropped.shape[1] < 16:
            return None

        new_w = max(16, round(cropped.shape[1] * IMAGE_HEIGHT / cropped.shape[0]))
        resized = cv2.resize(cropped, (new_w, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
        return resized
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build synthetic handwriting-font writers dataset.")
    parser.add_argument("--lines-per-font", type=int, default=24)
    parser.add_argument("--max-fonts", type=int, default=0, help="0 = all available valid fonts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    fonts_dir = ROOT / "data/fonts/handwriting"
    fonts_dir.mkdir(parents=True, exist_ok=True)
    out_root = ROOT / "data/font_writers"
    images_root = out_root / "images"
    images_root.mkdir(parents=True, exist_ok=True)

    # 1. Copy local Windows handwriting fonts
    win_fonts = Path("C:/Windows/Fonts")
    for fname in LOCAL_HANDWRITING_FONTS:
        src = win_fonts / fname
        if src.is_file():
            dst = fonts_dir / f"win_{fname}"
            if not dst.is_file():
                shutil.copy2(src, dst)

    # 2. Download Google Fonts Handwriting families
    families = fetch_google_handwriting_families()
    print(f"Found {len(families)} Google Fonts Handwriting families. Downloading...")
    downloaded = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(download_one_font, fam, fonts_dir) for fam in families]
        for fut in as_completed(futures):
            if fut.result() is not None:
                downloaded += 1
    print(f"Downloaded/cached {downloaded} Google Fonts.")

    all_fonts = sorted(list(fonts_dir.glob("*.ttf")) + list(fonts_dir.glob("*.otf")))
    valid_fonts = [f for f in all_fonts if is_valid_english_font(f)]
    if args.max_fonts > 0:
        valid_fonts = valid_fonts[: args.max_fonts]
    print(f"Validated {len(valid_fonts)} English-capable handwriting fonts.")

    # 3. Load real IAM transcriptions (keep only vocab-compatible lines <= 80 chars)
    vocab = CharacterVocabulary.load()
    iam_train_csv = ROOT / "data/processed/train_preprocessed.csv"
    with iam_train_csv.open("r", encoding="utf-8-sig", newline="") as f:
        iam_rows = list(csv.DictReader(f))
    texts = [
        r["transcription"].strip()
        for r in iam_rows
        if r.get("status", "").lower() == "ok"
        and 12 <= len(r.get("transcription", "").strip()) <= 75
        and len(vocab.encode(r["transcription"].strip())) == len(r["transcription"].strip())
    ]
    print(f"Loaded {len(texts)} clean IAM transcriptions for font rendering.")

    # 4. Split fonts 90% train / 10% val1
    font_indices = rng.permutation(len(valid_fonts))
    n_val = max(10, int(round(0.1 * len(valid_fonts))))
    val_set = set(font_indices[:n_val].tolist())

    train_rows, val_rows = [], []
    preview_samples = []

    for idx, font_path in enumerate(valid_fonts):
        writer_id = f"font_{idx:04d}_{font_path.stem[:18]}"
        writer_dir = images_root / writer_id
        writer_dir.mkdir(parents=True, exist_ok=True)

        writer_shear = float(rng.uniform(-0.18, 0.10))
        writer_size = int(rng.integers(32, 42))
        split_rows = val_rows if idx in val_set else train_rows

        for k in range(args.lines_per_font):
            form_id = f"{writer_id}_f{k // 6}"
            line_id = f"{writer_id}_{k:03d}"
            text = texts[int(rng.integers(0, len(texts)))]
            img = render_handwriting_line(font_path, text, rng, writer_shear, writer_size)
            if img is None:
                continue
            rel_path = Path("data/font_writers/images") / writer_id / f"{line_id}.png"
            cv2.imwrite(str(ROOT / rel_path), img)
            row = {
                "line_id": line_id,
                "form_id": form_id,
                "writer_id": writer_id,
                "status": "ok",
                "transcription": text,
                "processed_image_path": rel_path.as_posix(),
                "processed_width": str(img.shape[1]),
                "processed_height": str(img.shape[0]),
            }
            split_rows.append(row)
            if k == 0 and len(preview_samples) < 24:
                preview_samples.append((writer_id, ROOT / rel_path))

    fieldnames = [
        "line_id", "form_id", "writer_id", "status", "transcription",
        "processed_image_path", "processed_width", "processed_height"
    ]

    def write_csv(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    write_csv(out_root / "train_font_writers.csv", train_rows)
    write_csv(out_root / "val1_font_writers.csv", val_rows)

    # Create combined IAM + Font Writers training CSV
    iam_subset_rows = []
    for r in iam_rows:
        if r.get("status", "").lower() == "ok":
            iam_subset_rows.append({k: r.get(k, "") for k in fieldnames})
    combined_rows = iam_subset_rows + train_rows
    write_csv(out_root / "train_combined.csv", combined_rows)

    # Save contact sheet
    if preview_samples:
        sheet = Image.new("RGB", (900, 24 + len(preview_samples) * 76), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (wid, p) in enumerate(preview_samples):
            y = 12 + i * 76
            draw.text((12, y), wid, fill=(0, 0, 0))
            im = Image.open(p).convert("RGB")
            im.thumbnail((860, 54))
            sheet.paste(im, (12, y + 16))
        (out_root / "previews").mkdir(parents=True, exist_ok=True)
        sheet.save(out_root / "previews/font_writers_sheet.png")

    print(f"Done! Train font lines: {len(train_rows)}, Val1 font lines: {len(val_rows)}, Combined train: {len(combined_rows)}")


if __name__ == "__main__":
    main()

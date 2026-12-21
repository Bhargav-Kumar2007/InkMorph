from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.synthetic_pairs_v4 import generate_pair
from preprocessing.synthetic_pairs import build_contact_sheet
from preprocessing.sampling import writer_balanced_sample, writer_count_summary


SPLITS = ("train", "validation1", "validation2")  # test is deliberately excluded


def parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build v4 paired handwriting restoration dataset with camera effects."
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path, default=Path("data/restoration_synthetic_v4"))
    parser.add_argument(
        "--limit-per-split", type=int, default=48,
        help="Writer-balanced sample count per split; use 0 for all usable rows."
    )
    parser.add_argument("--variants-per-line", type=int, default=2)
    parser.add_argument("--seed", type=int, default=421)
    parser.add_argument("--canvas-height", type=int, default=160)
    parser.add_argument(
        "--templates-dir", type=Path, default=Path("data/restoration_templates"),
        help="Optional folder of blank Word-exported page images (PNG/JPG)."
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Delete only the selected output directory before generation."
    )
    args = parser.parse_args()

    if args.limit_per_split < 0 or args.variants_per_line < 1:
        raise SystemExit("--limit-per-split must be >= 0 and --variants-per-line >= 1")

    project_root = args.project_root.resolve()
    iam_root = project_root / "data" / "raw" / "iam"
    splits_root = project_root / "data" / "splits"
    output_root = args.output if args.output.is_absolute() else project_root / args.output
    output_root = output_root.resolve()

    if not iam_root.is_dir():
        raise SystemExit(f"IAM root not found: {iam_root}")
    for split in SPLITS:
        split_csv = splits_root / f"{split}.csv"
        if not split_csv.is_file():
            raise SystemExit(f"Required split CSV not found: {split_csv}")

    manifest_path = output_root / "manifest.csv"
    if manifest_path.exists() and not args.overwrite:
        raise SystemExit(
            f"Output already contains {manifest_path}. Choose another --output path, "
            "or use --overwrite to replace only this v4 output folder."
        )
    if output_root.exists() and args.overwrite:
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)
    templates_dir = (
        args.templates_dir if args.templates_dir.is_absolute()
        else project_root / args.templates_dir
    )
    word_templates = sorted(
        path for path in templates_dir.glob("*")
        if path.is_file()
        and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    ) if templates_dir.is_dir() else []
    if word_templates:
        print(f"Found {len(word_templates)} Word-exported paper template image(s) in {templates_dir}")
    else:
        print(f"No external Word templates found in {templates_dir}; using built-in ruled patterns.")

    all_manifest_rows: list[dict[str, str]] = []
    summary: dict[str, Any] = {}

    for split_index, split in enumerate(SPLITS):
        csv_path = splits_root / f"{split}.csv"
        source_rows = read_rows(csv_path)
        usable_rows = [
            row for row in source_rows
            if parse_bool(row.get("is_usable", "true"))
            and row.get("status", "ok").strip().lower() == "ok"
            and row.get("image_path", "").strip()
        ]
        split_seed = args.seed + (split_index + 1) * 100_003
        selection_rng = np.random.default_rng(split_seed)
        usable_rows = writer_balanced_sample(
            usable_rows, args.limit_per_split, selection_rng
        )
        generation_rng = np.random.default_rng(split_seed + 1)

        split_out = output_root / split
        input_dir = split_out / "inputs"
        target_dir = split_out / "targets"
        input_dir.mkdir(parents=True, exist_ok=True)
        target_dir.mkdir(parents=True, exist_ok=True)

        processed = 0
        missing = 0
        failed: list[str] = []
        split_rows: list[dict[str, str]] = []

        for row_index, row in enumerate(usable_rows):
            line_id = row.get("line_id", f"line_{row_index:06d}").strip()
            source_rel = Path(row["image_path"].replace("\\", "/"))
            source_path = iam_root / source_rel
            if not source_path.is_file():
                missing += 1
                failed.append(f"missing: {line_id} -> {source_path}")
                continue

            for variant in range(args.variants_per_line):
                sample_id = f"{safe_name(line_id)}_v{variant:02d}"
                try:
                    input_image, target_image, metadata = generate_pair(
                        source_path,
                        generation_rng,
                        canvas_height=args.canvas_height,
                        word_templates=word_templates,
                    )
                except Exception as exc:
                    failed.append(f"failed: {line_id}: {type(exc).__name__}: {exc}")
                    continue

                input_rel = Path(split) / "inputs" / f"{sample_id}.png"
                target_rel = Path(split) / "targets" / f"{sample_id}.png"
                input_image.save(output_root / input_rel, format="PNG", optimize=True)
                target_image.save(output_root / target_rel, format="PNG", optimize=True)

                pair_row = {
                    "sample_id": sample_id,
                    "split": split,
                    "line_id": line_id,
                    "writer_id": row.get("writer_id", ""),
                    "form_id": row.get("form_id", ""),
                    "transcription": row.get("transcription", ""),
                    "source_image_path": str(source_rel).replace("\\", "/"),
                    "input_path": input_rel.as_posix(),
                    "target_path": target_rel.as_posix(),
                    "pattern": metadata.pattern,
                    "ink_rgb": ",".join(map(str, metadata.ink_rgb)),
                    "rule_rgb": ",".join(map(str, metadata.rule_rgb)),
                    "rotation_degrees": f"{metadata.rotation_degrees:.4f}",
                    "rule_spacing_px": str(metadata.spacing),
                    "template_source": metadata.template_source,
                    "rule_strength": metadata.rule_strength,
                    "rule_thickness": str(metadata.rule_thickness),
                    "capture_profile": metadata.capture_profile,
                    "capture_exposure": f"{metadata.exposure:.5f}",
                    "capture_shadow_strength": f"{metadata.shadow_strength:.5f}",
                    "capture_noise_std": f"{metadata.noise_std:.5f}",
                    "capture_blur_radius": f"{metadata.blur_radius:.4f}",
                    "capture_jpeg_quality": str(metadata.jpeg_quality),
                    "capture_affine_shear_x": f"{metadata.affine_shear_x:.6f}",
                    "capture_affine_shear_y": f"{metadata.affine_shear_y:.6f}",
                    "width": str(input_image.width),
                    "height": str(input_image.height),
                }
                split_rows.append(pair_row)
                all_manifest_rows.append(pair_row)
                processed += 1

        sheet_path = output_root / "previews" / f"{split}_pairs.png"
        build_contact_sheet(split_rows, output_root, sheet_path, max_samples=12)
        writer_stats = writer_count_summary(split_rows)
        summary[split] = {
            "source_rows": len(source_rows),
            "usable_rows_selected": len(usable_rows),
            "pairs_written": processed,
            "sampling_strategy": "writer_balanced_round_robin",
            "writer_distribution": writer_stats,
            "missing_source_images": missing,
            "errors": len(failed),
            "contact_sheet": (
                str(sheet_path.relative_to(output_root)).replace("\\", "/")
                if split_rows else None
            ),
            "first_errors": failed[:10],
        }
        print(f"[{split}] pairs={processed}, missing={missing}, errors={len(failed)}")

    if not all_manifest_rows:
        raise SystemExit("No pairs were generated. Check IAM image paths and split manifests.")

    fieldnames = list(all_manifest_rows[0].keys())
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_manifest_rows)

    config = {
        "schema_version": 4,
        "seed": args.seed,
        "sampling_strategy": "writer_balanced_round_robin",
        "sampling_description": (
            "Rows are shuffled within writer groups and selected in rounds; "
            "each writer contributes at most one sample per round."
        ),
        "limit_per_split": args.limit_per_split,
        "variants_per_line": args.variants_per_line,
        "canvas_height": args.canvas_height,
        "word_templates_dir": str(templates_dir),
        "word_templates_found": [p.name for p in word_templates],
        "included_splits": list(SPLITS),
        "excluded_splits": ["test"],
        "pair_definition": (
            "input=ruled handwriting with paired simulated camera capture; "
            "target=same paper, handwriting and camera capture without ruling"
        ),
        "camera_augmentation": [
            "non-uniform exposure and illumination gradients",
            "broad soft shadows",
            "white-balance and colour-cast variation",
            "low-frequency paper mottling",
            "sensor noise",
            "mild affine camera skew",
            "optional optical softness",
            "JPEG compression round-trip",
        ],
        "shared_pair_transforms": True,
        "summary": summary,
    }
    (output_root / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    print(f"\nManifest: {manifest_path}")
    print(f"Total pairs: {len(all_manifest_rows)}")
    for split in SPLITS:
        stats = summary[split]["writer_distribution"]
        print(
            f"[{split}] unique_writers={stats['unique_writers']}, "
            f"samples_per_writer={stats['min_samples_per_writer']}.."
            f"{stats['max_samples_per_writer']}"
        )
    print("The IAM test split was not read or modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

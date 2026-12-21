from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.handwriting_restoration_unet import HandwritingRestorationUNet
from training.restoration_dataset import (
    PairedLinePatchDataset,
    make_writer_balanced_sampler,
    read_manifest,
)
from training.restoration_losses import psnr_score, restoration_loss, ssim_score


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train InkMorph line-level handwriting restoration U-Net v1."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/restoration_synthetic_v3"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/restoration_unet_v1"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-height", type=int, default=128)
    parser.add_argument("--patch-width", type=int, default=256)
    parser.add_argument("--validation-stride", type=int, default=192)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--edge-weight", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--cpu", action="store_true", help="Force CPU even when CUDA is available.")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_writer_splits(rows: list[dict]) -> dict:
    writers = {}
    for split_name in ("train", "validation1", "validation2"):
        writers[split_name] = {
            row["writer_id"].strip()
            for row in rows
            if row["split"].strip() == split_name
        }
        if not writers[split_name]:
            raise ValueError(f"Manifest has no rows for split '{split_name}'")
    names = list(writers)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            overlap = writers[first] & writers[second]
            if overlap:
                raise ValueError(
                    f"Writer leakage between {first} and {second}: {sorted(overlap)[:10]}"
                )
    return {name: len(value) for name, value in writers.items()}


def make_loader(dataset, batch_size: int, workers: int, *, sampler=None, shuffle=False, pin=False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(shuffle if sampler is None else False),
        num_workers=workers,
        pin_memory=pin,
        persistent_workers=(workers > 0),
        drop_last=False,
    )


def run_validation(model, loader, device, amp_enabled: bool, edge_weight: float) -> dict:
    model.eval()
    totals = {"loss": 0.0, "l1": 0.0, "edge": 0.0, "psnr": 0.0, "ssim": 0.0}
    count = 0
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                predictions = model(inputs)
            loss, l1, edge = restoration_loss(predictions, targets, edge_weight)
            batch_size = inputs.size(0)
            totals["loss"] += float(loss.item()) * batch_size
            totals["l1"] += float(l1.item()) * batch_size
            totals["edge"] += float(edge.item()) * batch_size
            totals["psnr"] += float(psnr_score(predictions, targets).item()) * batch_size
            totals["ssim"] += float(ssim_score(predictions, targets).item()) * batch_size
            count += batch_size
    if count == 0:
        raise RuntimeError("Validation loader produced no patches")
    return {key: value / count for key, value in totals.items()} | {"patches": count}


def save_checkpoint(path: Path, model, optimizer, scaler, epoch: int, best_val: float, config: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": "HandwritingRestorationUNet",
            "model_config": {"in_channels": 3, "out_channels": 3, "base_channels": config["base_channels"]},
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "best_val_l1": best_val,
            "config": config,
        },
        path,
    )


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    if args.num_workers < 0:
        raise ValueError("num-workers cannot be negative")

    seed_everything(args.seed)
    data_root = (ROOT / args.data_root).resolve() if not args.data_root.is_absolute() else args.data_root.resolve()
    manifest_path = args.manifest or (args.data_root / "manifest.csv")
    manifest_path = (ROOT / manifest_path).resolve() if not manifest_path.is_absolute() else manifest_path.resolve()
    output_dir = (ROOT / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir.resolve()

    rows = read_manifest(manifest_path)
    unexpected = sorted({row["split"].strip() for row in rows} - {"train", "validation1", "validation2"})
    if unexpected:
        raise ValueError(
            f"Unexpected split(s) in restoration manifest: {unexpected}. "
            "Test data must not be included in this training manifest."
        )
    writer_counts = validate_writer_splits(rows)

    train_ds = PairedLinePatchDataset(manifest_path, data_root, "train", args.patch_height,
                                      args.patch_width, training=True,
                                      validation_stride=args.validation_stride)
    val1_ds = PairedLinePatchDataset(manifest_path, data_root, "validation1", args.patch_height,
                                     args.patch_width, training=False,
                                     validation_stride=args.validation_stride)
    val2_ds = PairedLinePatchDataset(manifest_path, data_root, "validation2", args.patch_height,
                                     args.patch_width, training=False,
                                     validation_stride=args.validation_stride)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp_enabled = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    pin_memory = device.type == "cuda"

    sampler = make_writer_balanced_sampler(train_ds.writer_ids, args.seed)
    train_loader = make_loader(train_ds, args.batch_size, args.num_workers,
                               sampler=sampler, pin=pin_memory)
    val1_loader = make_loader(val1_ds, args.batch_size, args.num_workers, pin=pin_memory)
    val2_loader = make_loader(val2_ds, args.batch_size, args.num_workers, pin=pin_memory)

    model = HandwritingRestorationUNet(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    config = {
        "data_root": str(data_root),
        "manifest": str(manifest_path),
        "output_dir": str(output_dir),
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "patch_height": args.patch_height,
        "patch_width": args.patch_width,
        "validation_stride": args.validation_stride,
        "base_channels": args.base_channels,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "edge_weight": args.edge_weight,
        "patience": args.patience,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "device": str(device),
        "mixed_precision": amp_enabled,
        "split_writer_counts": writer_counts,
        "split_line_pairs": {"train": len(train_ds.rows), "validation1": len(val1_ds.rows), "validation2": len(val2_ds.rows)},
        "patch_counts": {"train_per_epoch": len(train_ds), "validation1": len(val1_ds), "validation2": len(val2_ds)},
        "sampler": "WeightedRandomSampler with inverse writer-frequency weights; replacement=True",
        "loss": "L1 + edge_weight * Sobel-edge L1",
        "model": "Residual U-Net RGB-to-RGB with GroupNorm and sigmoid output",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    start_epoch = 1
    best_val = math.inf
    if args.resume:
        resume_path = args.resume if args.resume.is_absolute() else (ROOT / args.resume).resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        expected_base = checkpoint.get("model_config", {}).get("base_channels")
        if expected_base != args.base_channels:
            raise ValueError(f"Resume checkpoint base_channels={expected_base}, requested {args.base_channels}")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_val = float(checkpoint.get("best_val_l1", math.inf))
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    metrics_path = output_dir / "metrics.csv"
    existing_metrics = metrics_path.exists() and start_epoch > 1
    metrics_file = metrics_path.open("a" if existing_metrics else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(metrics_file, fieldnames=[
        "epoch", "train_loss", "train_l1", "train_edge", "val1_loss", "val1_l1",
        "val1_edge", "val1_psnr", "val1_ssim", "learning_rate", "seconds"
    ])
    if not existing_metrics:
        writer.writeheader()

    print("=" * 72)
    print("InkMorph Restoration U-Net v1")
    print(f"Device: {device} | AMP: {amp_enabled} | Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Train pairs: {len(train_ds.rows):,} | balanced writers: {writer_counts['train']} | patches/epoch: {len(train_ds):,}")
    print(f"Validation1 patches: {len(val1_ds):,} | Validation2 patches: {len(val2_ds):,}")
    print("Test split: not loaded and not used.")
    print("=" * 72)

    epochs_without_improvement = 0
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_start = time.time()
            model.train()
            train_totals = {"loss": 0.0, "l1": 0.0, "edge": 0.0}
            seen = 0
            for step, (inputs, targets) in enumerate(train_loader, start=1):
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                    predictions = model(inputs)
                loss, l1, edge = restoration_loss(predictions, targets, args.edge_weight)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                batch = inputs.size(0)
                train_totals["loss"] += float(loss.item()) * batch
                train_totals["l1"] += float(l1.item()) * batch
                train_totals["edge"] += float(edge.item()) * batch
                seen += batch
                if step % 100 == 0 or step == len(train_loader):
                    print(f"Epoch {epoch:02d}/{args.epochs} | step {step:04d}/{len(train_loader):04d} | loss {loss.item():.5f}")

            train_metrics = {key: value / max(1, seen) for key, value in train_totals.items()}
            val_metrics = run_validation(model, val1_loader, device, amp_enabled, args.edge_weight)
            scheduler.step(val_metrics["l1"])
            current_lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - epoch_start
            writer.writerow({
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_l1": train_metrics["l1"],
                "train_edge": train_metrics["edge"],
                "val1_loss": val_metrics["loss"],
                "val1_l1": val_metrics["l1"],
                "val1_edge": val_metrics["edge"],
                "val1_psnr": val_metrics["psnr"],
                "val1_ssim": val_metrics["ssim"],
                "learning_rate": current_lr,
                "seconds": elapsed,
            })
            metrics_file.flush()
            print(
                f"\n[EPOCH {epoch:02d}] train L1={train_metrics['l1']:.5f} "
                f"| val1 L1={val_metrics['l1']:.5f} "
                f"| PSNR={val_metrics['psnr']:.2f} dB "
                f"| SSIM={val_metrics['ssim']:.4f} "
                f"| LR={current_lr:.2e} | {elapsed:.1f}s"
            )
            save_checkpoint(output_dir / "last.pt", model, optimizer, scaler, epoch, best_val, config)

            if val_metrics["l1"] < best_val:
                best_val = val_metrics["l1"]
                epochs_without_improvement = 0
                save_checkpoint(output_dir / "best.pt", model, optimizer, scaler, epoch, best_val, config)
                print(f"Saved new best checkpoint (validation1 L1={best_val:.6f})")
            else:
                epochs_without_improvement += 1
                print(f"No validation1 improvement: {epochs_without_improvement}/{args.patience}")
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation1 did not improve.")
                break
    finally:
        metrics_file.close()

    best_path = output_dir / "best.pt"
    if not best_path.is_file():
        raise RuntimeError("Training ended without a best checkpoint")
    best_checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    val2_metrics = run_validation(model, val2_loader, device, amp_enabled, args.edge_weight)
    final_report = {
        "checkpoint": str(best_path),
        "best_epoch": best_checkpoint["epoch"],
        "best_validation1_l1": best_checkpoint["best_val_l1"],
        "validation2_final": val2_metrics,
        "validation2_role": "independent final check; not used for checkpoint selection",
        "test_split": "not used",
    }
    (output_dir / "final_evaluation.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print("\nTraining complete.")
    print(json.dumps(final_report, indent=2))
    print(f"\nBest model: {best_path}")


if __name__ == "__main__":
    main()

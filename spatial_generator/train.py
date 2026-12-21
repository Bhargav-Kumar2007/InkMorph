"""Train SpatialHandwritingGenerator with Spatial Cross-Attention + Contrastive InfoNCE + PatchGAN."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.crnn import CRNN
from models.generator_v3 import WriterPatchDiscriminator
from models.style_encoder import WriterStyleEncoder
from spatial_generator.model import SpatialHandwritingGenerator, extract_spatial_style_tokens
from training.data_loader import CharacterVocabulary
from training.episodes import create_episode_loader
from training.generator_losses import (
    edge_loss,
    extract_generated_style,
    recognition_loss,
    reconstruction_loss,
    style_consistency_loss,
)
from training.metrics import calculate_cer, greedy_decode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train InkMorph Spatial Generator.")
    parser.add_argument("--train-csv", type=Path, default=ROOT / "data/font_writers/train_combined.csv")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--episodes-per-writer", type=int, default=2)
    parser.add_argument("--lr-g", type=float, default=1.5e-4)
    parser.add_argument("--lr-d", type=float, default=1.5e-4)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints/spatial_generator")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_frozen_style_encoder(device: torch.device) -> WriterStyleEncoder:
    ckpt = torch.load(ROOT / "checkpoints/style_encoder/best.pt", map_location="cpu", weights_only=True)
    model = WriterStyleEncoder(
        num_writers=len(ckpt["writer_to_label"]),
        embedding_dim=ckpt["config"]["embedding_dim"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_frozen_crnn(vocab: CharacterVocabulary, device: torch.device) -> CRNN:
    ckpt = torch.load(ROOT / "checkpoints/crnn/best.pt", map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = CRNN(
        num_classes=len(vocab),
        hidden_size=cfg["hidden_size"],
        lstm_layers=cfg["lstm_layers"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def contrastive_style_loss(
    fake_style: torch.Tensor,
    real_style: torch.Tensor,
    writer_ids: list[str],
    temperature: float = 0.1,
) -> torch.Tensor:
    """InfoNCE loss pushing generated style toward its own writer and away from other writers."""
    if fake_style.size(0) < 2:
        return torch.zeros((), device=fake_style.device)
    fake_n = F.normalize(fake_style, p=2, dim=-1)
    real_n = F.normalize(real_style, p=2, dim=-1)
    logits = torch.matmul(fake_n, real_n.t()) / temperature  # (B, B)
    labels = torch.arange(fake_style.size(0), device=fake_style.device)
    # Mask out accidental same-writer pairs in the denominator except diagonal
    same_writer = torch.tensor(
        [[w1 == w2 for w2 in writer_ids] for w1 in writer_ids],
        device=fake_style.device,
        dtype=torch.bool,
    )
    same_writer.fill_diagonal_(False)
    logits = logits.masked_fill(same_writer, -1e4)
    return F.cross_entropy(logits, labels)


@torch.inference_mode()
def evaluate(
    gen: SpatialHandwritingGenerator,
    style_enc: WriterStyleEncoder,
    crnn: CRNN,
    vocab: CharacterVocabulary,
    loader,
    device: torch.device,
) -> dict:
    gen.eval()
    l1_sum, cos_sum, cer_sum, count = 0.0, 0.0, 0.0, 0
    for batch in loader:
        sup_im = batch["support_images"].to(device)
        sup_w = batch["support_widths"].to(device)
        tgt_im = batch["target_images"].to(device)
        tgt_w = batch["target_widths"].to(device)
        tokens = batch["text_tokens"].to(device)
        text_lens = batch["text_lengths"]
        texts = batch["texts"]

        global_style, ref_tokens, ref_mask = extract_spatial_style_tokens(style_enc, sup_im, sup_w)
        out = gen(tokens, text_lens, global_style, ref_tokens, ref_mask, tgt_w, z=None)
        fake = out["reconstruction"]
        if fake.shape[-1] < tgt_im.shape[-1]:
            fake = F.pad(fake, (0, tgt_im.shape[-1] - fake.shape[-1]), value=1.0)

        bsz = fake.size(0)
        l1_val = float(reconstruction_loss(fake, tgt_im, tgt_w, ink_weight=4.0).item())
        fake_style = extract_generated_style(style_enc, fake, tgt_w)
        cos_val = float(F.cosine_similarity(fake_style, global_style, dim=-1).mean().item())

        log_probs = crnn(fake)
        in_lens = torch.div(tgt_w, 4, rounding_mode="floor").clamp(min=1)
        preds = greedy_decode(log_probs, in_lens, vocab)
        batch_cer = calculate_cer(texts, preds)

        l1_sum += l1_val * bsz
        cos_sum += cos_val * bsz
        cer_sum += batch_cer * bsz
        count += bsz

    return {
        "val_l1": l1_sum / max(1, count),
        "val_style_cos": cos_sum / max(1, count),
        "val_cer": cer_sum / max(1, count),
        "samples": count,
    }


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = args.output_dir if args.output_dir.is_absolute() else (ROOT / args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab = CharacterVocabulary.load()
    style_enc = load_frozen_style_encoder(device)
    crnn = load_frozen_crnn(vocab, device)

    train_csv = args.train_csv if args.train_csv.is_absolute() else (ROOT / args.train_csv)
    train_ds, train_loader = create_episode_loader(
        csv_path=train_csv,
        vocabulary=vocab,
        num_references=5,
        batch_size=args.batch_size,
        training=True,
        shuffle=True,
        mode="mixed",
        cross_form_probability=0.5,
        episodes_per_writer=args.episodes_per_writer,
        seed=args.seed,
    )
    val_ds, val_loader = create_episode_loader(
        csv_path=ROOT / "data/processed/validation1_preprocessed.csv",
        vocabulary=vocab,
        num_references=5,
        batch_size=args.batch_size,
        training=False,
        shuffle=False,
        mode="cross_form",
        episodes_per_writer=1,
        seed=args.seed,
    )

    gen = SpatialHandwritingGenerator(vocab_size=len(vocab)).to(device)
    disc = WriterPatchDiscriminator(style_dim=256).to(device)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr_g, betas=(0.5, 0.999), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.999), weight_decay=1e-4)

    print("=" * 72)
    print("INKMORPH SPATIAL GENERATOR (Cross-Attn + InfoNCE + PatchGAN)")
    print(f"Device: {device} | G params: {sum(p.numel() for p in gen.parameters()):,} | D params: {sum(p.numel() for p in disc.parameters()):,}")
    print(f"Train episodes/epoch: {len(train_ds)} | Val1 episodes: {len(val_ds)}")
    print("=" * 72)

    metrics_path = output_dir / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(
            mf,
            fieldnames=[
                "epoch", "g_loss", "d_loss", "l1", "ctc", "style_loss", "contrastive", "adv",
                "val_l1", "val_style_cos", "val_cer", "seconds"
            ],
        )
        writer.writeheader()

        best_score = -math.inf
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            train_ds.epoch = epoch
            gen.train()
            disc.train()

            totals = {"g": 0.0, "d": 0.0, "l1": 0.0, "ctc": 0.0, "style": 0.0, "nce": 0.0, "adv": 0.0}
            seen = 0

            adv_weight = 0.0 if epoch < 2 else min(0.15, 0.15 * (epoch - 1) / 3.0)
            style_weight = 0.0 if epoch < 2 else min(0.30, 0.30 * (epoch - 1) / 3.0)
            nce_weight = 0.0 if epoch < 2 else min(0.25, 0.25 * (epoch - 1) / 3.0)

            for step, batch in enumerate(train_loader, start=1):
                sup_im = batch["support_images"].to(device)
                sup_w = batch["support_widths"].to(device)
                tgt_im = batch["target_images"].to(device)
                tgt_w = batch["target_widths"].to(device)
                tokens = batch["text_tokens"].to(device)
                text_lens = batch["text_lengths"]
                writer_ids = batch["writer_ids"]

                global_style, ref_tokens, ref_mask = extract_spatial_style_tokens(style_enc, sup_im, sup_w)
                z = torch.randn(tokens.size(0), gen.latent_dim, device=device)

                out = gen(tokens, text_lens, global_style, ref_tokens, ref_mask, tgt_w, z=z)
                fake = out["reconstruction"]
                if fake.shape[-1] < tgt_im.shape[-1]:
                    fake = F.pad(fake, (0, tgt_im.shape[-1] - fake.shape[-1]), value=1.0)

                # --- 1. Discriminator ---
                opt_d.zero_grad(set_to_none=True)
                d_real = disc(tgt_im, global_style, tgt_w)
                d_fake = disc(fake.detach(), global_style, tgt_w)
                d_loss = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                opt_d.step()

                # --- 2. Generator ---
                opt_g.zero_grad(set_to_none=True)
                l1_val = reconstruction_loss(fake, tgt_im, tgt_w, ink_weight=4.0)
                edge_val = edge_loss(fake, tgt_im, tgt_w)
                ctc_val = recognition_loss(crnn, fake, tokens, text_lens, tgt_w)

                if style_weight > 0 or nce_weight > 0:
                    fake_style = extract_generated_style(style_enc, fake, tgt_w)
                    style_val = style_consistency_loss(fake_style, global_style)
                    nce_val = contrastive_style_loss(fake_style, global_style, writer_ids)
                else:
                    style_val = torch.zeros((), device=device)
                    nce_val = torch.zeros((), device=device)

                if adv_weight > 0:
                    adv_val = -disc(fake, global_style, tgt_w).mean()
                else:
                    adv_val = torch.zeros((), device=device)

                g_loss = (
                    0.40 * l1_val
                    + 0.20 * edge_val
                    + 0.25 * ctc_val
                    + style_weight * style_val
                    + nce_weight * nce_val
                    + adv_weight * adv_val
                )
                g_loss.backward()
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
                opt_g.step()

                bsz = tokens.size(0)
                totals["g"] += float(g_loss.item()) * bsz
                totals["d"] += float(d_loss.item()) * bsz
                totals["l1"] += float(l1_val.item()) * bsz
                totals["ctc"] += float(ctc_val.item()) * bsz
                totals["style"] += float(style_val.item()) * bsz
                totals["nce"] += float(nce_val.item()) * bsz
                totals["adv"] += float(adv_val.item()) * bsz
                seen += bsz

                if step % 100 == 0 or step == len(train_loader):
                    print(
                        f"Epoch {epoch:02d}/{args.epochs} | step {step:04d}/{len(train_loader):04d} "
                        f"| G={g_loss.item():.4f} D={d_loss.item():.4f} CTC={ctc_val.item():.3f} NCE={nce_val.item():.3f}"
                    )

            val_metrics = evaluate(gen, style_enc, crnn, vocab, val_loader, device)
            elapsed = time.time() - t0
            row = {
                "epoch": epoch,
                "g_loss": totals["g"] / seen,
                "d_loss": totals["d"] / seen,
                "l1": totals["l1"] / seen,
                "ctc": totals["ctc"] / seen,
                "style_loss": totals["style"] / seen,
                "contrastive": totals["nce"] / seen,
                "adv": totals["adv"] / seen,
                "val_l1": val_metrics["val_l1"],
                "val_style_cos": val_metrics["val_style_cos"],
                "val_cer": val_metrics["val_cer"],
                "seconds": elapsed,
            }
            writer.writerow(row)
            mf.flush()

            score = val_metrics["val_style_cos"] - 0.5 * val_metrics["val_cer"]
            print(
                f"\n[EPOCH {epoch:02d}] val_L1={val_metrics['val_l1']:.4f} "
                f"| val_style_cos={val_metrics['val_style_cos']:.4f} "
                f"| val_CER={val_metrics['val_cer']:.4f} | score={score:.4f} | {elapsed:.1f}s"
            )

            ckpt_payload = {
                "epoch": epoch,
                "model_state_dict": gen.state_dict(),
                "disc_state_dict": disc.state_dict(),
                "val_metrics": val_metrics,
                "vocab_size": len(vocab),
            }
            torch.save(ckpt_payload, output_dir / "last.pt")
            if score > best_score:
                best_score = score
                torch.save(ckpt_payload, output_dir / "best.pt")
                print(f"Saved new best checkpoint (score={best_score:.4f})")

    (output_dir / "summary.json").write_text(
        json.dumps({"best_score": best_score, "epochs": args.epochs}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()


from pathlib import Path
from collections import defaultdict
import sys
import random
import csv
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from training.style_data import (
    IAMStyleDataset,
    WriterPKBatchSampler
)

from models.style_encoder import WriterStyleEncoder


# ==================================================
# CONFIGURATION
# ==================================================

CONFIG = {

    "epochs": 20,

    "writers_per_batch": 8,

    "samples_per_writer": 2,

    "validation_batch_size": 32,

    "embedding_dim": 256,

    "learning_rate": 3e-4,

    "weight_decay": 1e-4,

    "contrastive_weight": 0.5,

    "temperature": 0.07,

    "gradient_clip": 1.0,

    "early_stopping_patience": 6,

    "seed": 42
}


TRAIN_CSV = ROOT / "data/processed/train_preprocessed.csv"

VAL_CSV = ROOT / "data/processed/validation1_preprocessed.csv"

CHECKPOINT_DIR = ROOT / "checkpoints/style_encoder"

LOG_DIR = ROOT / "logs/style_encoder"

DEVICE = torch.device("cuda")


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==================================================
# SUPERVISED CONTRASTIVE LOSS
# ==================================================

def supervised_contrastive_loss(
    embeddings,
    labels,
    temperature=0.07
):

    # Normalized embedding similarity.

    similarity = (
        embeddings @ embeddings.T
    ) / temperature

    # Numerical stabilization.

    similarity = similarity - similarity.max(
        dim=1,
        keepdim=True
    ).values.detach()

    labels = labels.view(-1, 1)

    positive_mask = (
        labels == labels.T
    ).float()

    # Remove self-comparisons.

    identity = torch.eye(
        labels.size(0),
        device=labels.device
    )

    positive_mask = positive_mask * (
        1.0 - identity
    )

    exp_similarity = torch.exp(similarity)

    denominator_mask = 1.0 - identity

    denominator = (
        exp_similarity * denominator_mask
    ).sum(dim=1, keepdim=True)

    log_probability = (
        similarity - torch.log(denominator + 1e-12)
    )

    positive_count = positive_mask.sum(dim=1)

    if (positive_count == 0).any():
        raise ValueError(
            "A batch contains an anchor without positive samples."
        )

    mean_positive_log_probability = (
        positive_mask * log_probability
    ).sum(dim=1) / positive_count

    loss = -mean_positive_log_probability.mean()

    return loss


# ==================================================
# VALIDATION EMBEDDINGS
# ==================================================

@torch.inference_mode()
def extract_validation_embeddings(
    model,
    loader
):

    model.eval()

    all_embeddings = []
    all_writers = []

    for batch in loader:

        images = batch["image"].to(
            DEVICE,
            non_blocking=True
        )

        widths = batch["valid_width"].to(
            DEVICE,
            non_blocking=True
        )

        embeddings = model.encode(
            images,
            widths
        )

        all_embeddings.append(
            embeddings.cpu().numpy()
        )

        all_writers.extend(
            batch["writer_id"]
        )

    embeddings = np.concatenate(
        all_embeddings,
        axis=0
    )

    return embeddings, np.asarray(all_writers)


# ==================================================
# WRITER RETRIEVAL METRICS
# ==================================================

def calculate_verification_metrics(
    embeddings,
    writer_ids
):

    # Pairwise cosine similarity.
    # Embeddings are already L2 normalized.

    similarities = embeddings @ embeddings.T

    count = len(writer_ids)

    # Retrieve upper triangular pairs only.

    i, j = np.triu_indices(
        count,
        k=1
    )

    pair_scores = similarities[i, j]

    same_writer = (
        writer_ids[i] == writer_ids[j]
    )

    if not same_writer.any() or same_writer.all():

        raise ValueError(
            "Need both positive and negative writer pairs."
        )

    auc = roc_auc_score(
        same_writer.astype(np.uint8),
        pair_scores
    )

    # For every sample, find the nearest
    # other sample in embedding space.

    similarities = similarities.copy()

    np.fill_diagonal(
        similarities,
        -np.inf
    )

    nearest = similarities.argmax(
        axis=1
    )

    top1 = np.mean(
        writer_ids[nearest] == writer_ids
    )

    return float(auc), float(top1)


# ==================================================
# SAVE CHECKPOINT
# ==================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_auc,
    writer_to_label
):

    torch.save({

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "best_validation_auc": best_auc,

        "writer_to_label": writer_to_label,

        "config": CONFIG,

        "model_name": "InkMorph-WriterStyleEncoder-v1"

    }, path)


# ==================================================
# MAIN TRAINING
# ==================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for training."
        )

    set_seed(CONFIG["seed"])

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    writer = SummaryWriter(
        log_dir=str(LOG_DIR)
    )

    torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------
    # LOAD TRAINING DATASET
    # ------------------------------------------------

    train_dataset = IAMStyleDataset(
        TRAIN_CSV,
        training=True
    )

    train_writer_ids = sorted(
        train_dataset.writer_indices.keys()
    )

    writer_to_label = {
        writer_id: index
        for index, writer_id
        in enumerate(train_writer_ids)
    }

    train_dataset.writer_to_label = writer_to_label

    num_writers = len(writer_to_label)

    sampler = WriterPKBatchSampler(
        train_dataset,
        writers_per_batch=CONFIG["writers_per_batch"],
        samples_per_writer=CONFIG["samples_per_writer"],
        seed=CONFIG["seed"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=0,
        pin_memory=True
    )

    # ------------------------------------------------
    # VALIDATION DATASET
    # ------------------------------------------------

    val_dataset = IAMStyleDataset(
        VAL_CSV,
        training=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG["validation_batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # ------------------------------------------------
    # MODEL
    # ------------------------------------------------

    model = WriterStyleEncoder(
        num_writers=num_writers,
        embedding_dim=CONFIG["embedding_dim"]
    ).to(DEVICE)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print("=" * 55)
    print("INKMORPH STYLE ENCODER TRAINING")
    print("=" * 55)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Training writers:", num_writers)
    print("Training lines:", len(train_dataset))
    print("Validation writers:", len(val_dataset.writer_indices))
    print("Validation lines:", len(val_dataset))
    print("Parameters:", f"{parameter_count:,}")
    print("Batch size:", CONFIG["writers_per_batch"] * CONFIG["samples_per_writer"])

    # ------------------------------------------------
    # OPTIMIZER AND LOSSES
    # ------------------------------------------------

    classification_loss = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    best_auc = 0.0

    epochs_without_improvement = 0

    # ------------------------------------------------
    # TRAINING LOOP
    # ------------------------------------------------

    for epoch in range(1, CONFIG["epochs"] + 1):

        model.train()

        total_loss = 0.0
        total_ce = 0.0
        total_supcon = 0.0

        correct = 0
        total = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{CONFIG['epochs']}"
        )

        for batch in progress:

            images = batch["image"].to(
                DEVICE,
                non_blocking=True
            )

            widths = batch["valid_width"].to(
                DEVICE,
                non_blocking=True
            )

            labels = batch["writer_label"].to(
                DEVICE,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            embeddings, logits = model(
                images,
                widths
            )

            ce_loss = classification_loss(
                logits,
                labels
            )

            supcon_loss = supervised_contrastive_loss(
                embeddings,
                labels,
                temperature=CONFIG["temperature"]
            )

            loss = (
                ce_loss
                + CONFIG["contrastive_weight"] * supcon_loss
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite style loss")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                CONFIG["gradient_clip"],
                error_if_nonfinite=True
            )

            optimizer.step()

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            total_ce += ce_loss.item() * batch_size

            total_supcon += supcon_loss.item() * batch_size

            correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            total += batch_size

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{100*correct/total:.1f}%"
            )

        train_loss = total_loss / total

        train_ce = total_ce / total

        train_supcon = total_supcon / total

        train_accuracy = correct / total

        # ------------------------------------------------
        # VALIDATION
        # ------------------------------------------------

        embeddings, validation_writers = (
            extract_validation_embeddings(
                model,
                val_loader
            )
        )

        val_auc, val_top1 = calculate_verification_metrics(
            embeddings,
            validation_writers
        )

        scheduler.step(val_auc)

        current_lr = optimizer.param_groups[0]["lr"]

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print("\n" + "=" * 55)

        print(f"EPOCH {epoch}")

        print(f"Training loss: {train_loss:.5f}")

        print(f"Classification loss: {train_ce:.5f}")

        print(f"Contrastive loss: {train_supcon:.5f}")

        print(f"Training writer accuracy: {train_accuracy:.4%}")

        print(f"Validation ROC-AUC: {val_auc:.4%}")

        print(f"Validation Top-1 retrieval: {val_top1:.4%}")

        print(f"Learning rate: {current_lr:.7f}")

        print(f"Peak GPU memory: {peak_memory:.2f} GB")

        # ------------------------------------------------
        # TENSORBOARD
        # ------------------------------------------------

        writer.add_scalar("Loss/Train", train_loss, epoch)

        writer.add_scalar("Loss/Classification", train_ce, epoch)

        writer.add_scalar("Loss/Contrastive", train_supcon, epoch)

        writer.add_scalar("Accuracy/Train_Writer", train_accuracy, epoch)

        writer.add_scalar("Verification/ROC_AUC", val_auc, epoch)

        writer.add_scalar("Verification/Top1", val_top1, epoch)

        writer.add_scalar("GPU/Peak_Memory_GB", peak_memory, epoch)

        # ------------------------------------------------
        # CHECKPOINTS
        # ------------------------------------------------

        save_checkpoint(
            CHECKPOINT_DIR / "last.pt",
            model,
            optimizer,
            scheduler,
            epoch,
            best_auc,
            writer_to_label
        )

        if val_auc > best_auc:

            best_auc = val_auc

            epochs_without_improvement = 0

            save_checkpoint(
                CHECKPOINT_DIR / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_auc,
                writer_to_label
            )

            print("BEST STYLE CHECKPOINT UPDATED")

        else:

            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >= CONFIG["early_stopping_patience"]
        ):

            print("Early stopping triggered.")

            break

    writer.close()

    print("\n" + "=" * 55)
    print("STYLE ENCODER TRAINING COMPLETED")
    print("Best validation ROC-AUC:", best_auc)
    print("Best checkpoint:", CHECKPOINT_DIR / "best.pt")

    print(
        "Peak GPU memory:",
        round(
            torch.cuda.max_memory_allocated() / 1024**3,
            2
        ),
        "GB"
    )

    print("=" * 55)


if __name__ == "__main__":
    main()

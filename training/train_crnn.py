
from pathlib import Path
import sys
import random

import numpy as np
import torch
import torch.nn as nn

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from models.crnn import CRNN

from training.data_loader import (
    CharacterVocabulary,
    create_dataloader
)

from training.metrics import (
    greedy_decode,
    calculate_cer
)


# ==================================================
# CONFIGURATION
# ==================================================

CONFIG = {

    "precision": "float32",

    "batch_size": 8,

    "epochs": 10,

    "learning_rate": 3e-4,

    "weight_decay": 1e-4,

    "hidden_size": 256,

    "lstm_layers": 2,

    "dropout": 0.2,

    "gradient_clip": 5.0,

    "early_stopping_patience": 5,

    "seed": 42,

}

DEVICE = torch.device("cuda")

VOCAB_PATH = ROOT / "data/processed/vocab.json"

TRAIN_CSV = ROOT / "data/processed/train_preprocessed.csv"

VAL_CSV = ROOT / "data/processed/validation1_preprocessed.csv"

CHECKPOINT_DIR = ROOT / "checkpoints/crnn"

LOG_DIR = ROOT / "logs/crnn"


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==================================================
# TRAINING
# ==================================================


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    vocabulary
):

    model.train()

    running_loss = 0.0
    sample_count = 0

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for batch in progress:

        images = batch["images"].to(
            DEVICE,
            non_blocking=True
        )

        targets = batch["targets"].to(DEVICE)

        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]

        optimizer.zero_grad(set_to_none=True)

        # FULL FP32 FORWARD PASS
        log_probs = model(images)

        if not torch.isfinite(log_probs).all():

            raise RuntimeError(
                f"Non-finite model output. "
                f"Batch: {batch['line_ids']}"
            )

        # FULL FP32 CTC LOSS
        loss = criterion(
            log_probs,
            targets,
            input_lengths,
            target_lengths
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                f"Non-finite loss: {loss.item()}. "
                f"Batch: {batch['line_ids']}"
            )

        # Standard backward propagation.
        loss.backward()

        # Diagnose individual parameter gradients.
        bad_gradients = []

        for name, parameter in model.named_parameters():

            if parameter.grad is not None:

                if not torch.isfinite(parameter.grad).all():

                    bad_gradients.append(name)

        if bad_gradients:

            raise RuntimeError(
                "Non-finite gradients detected in: "
                + ", ".join(bad_gradients)
                + f"\nBatch: {batch['line_ids']}"
                + f"\nLoss: {loss.item()}"
            )

        # Clip gradients after checking their validity.
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=CONFIG["gradient_clip"],
            error_if_nonfinite=True
        )

        optimizer.step()

        batch_size = images.size(0)

        running_loss += loss.item() * batch_size

        sample_count += batch_size

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            grad=f"{grad_norm.item():.2f}"
        )

    return running_loss / max(sample_count, 1)



# ==================================================
# VALIDATION
# ==================================================

@torch.inference_mode()
def validate(
    model,
    loader,
    criterion,
    vocabulary
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_references = []
    all_predictions = []

    for batch in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

        images = batch["images"].to(
            DEVICE,
            non_blocking=True
        )

        targets = batch["targets"].to(DEVICE)

        input_lengths = batch["input_lengths"]

        target_lengths = batch["target_lengths"]

        log_probs = model(images)

        loss = criterion(        
            log_probs,        
            targets,
            input_lengths,
            target_lengths
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite validation loss"
            )

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size

        total_samples += batch_size

        predictions = greedy_decode(
            log_probs,
            input_lengths,
            vocabulary
        )

        all_predictions.extend(predictions)

        all_references.extend(batch["texts"])

    validation_loss = total_loss / max(
        total_samples,
        1
    )

    validation_cer = calculate_cer(
        all_references,
        all_predictions
    )

    return (
        validation_loss,
        validation_cer,
        all_references,
        all_predictions
    )


# ==================================================
# CHECKPOINT SAVING
# ==================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    best_cer,
    vocabulary
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "best_validation_cer": best_cer,

        "vocabulary": vocabulary.characters,

        "config": CONFIG,

        "model_name": "InkMorph-CRNN-v1"

    }

    torch.save(
        checkpoint,
        path
    )


# ==================================================
# MAIN
# ==================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for this training experiment"
        )

    set_seed(CONFIG["seed"])

    torch.cuda.reset_peak_memory_stats()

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

    print("=" * 60)
    print("INKMORPH CRNN TRAINING")
    print("=" * 60)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Batch size:", CONFIG["batch_size"])

    print("Epochs:", CONFIG["epochs"])

    print("Precision: FP16 mixed precision")

    # --------------------------------------------------
    # LOAD VOCABULARY
    # --------------------------------------------------

    vocabulary = CharacterVocabulary.load(
        VOCAB_PATH
    )

    print("CTC classes:", len(vocabulary))

    # --------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------

    train_dataset, train_loader = create_dataloader(
        TRAIN_CSV,
        vocabulary,
        batch_size=CONFIG["batch_size"],
        shuffle=True
    )

    val_dataset, val_loader = create_dataloader(
        VAL_CSV,
        vocabulary,
        batch_size=CONFIG["batch_size"],
        shuffle=False
    )

    print("Training samples:", len(train_dataset))

    print("Validation samples:", len(val_dataset))

    # --------------------------------------------------
    # MODEL
    # --------------------------------------------------

    model = CRNN(
        num_classes=len(vocabulary),
        hidden_size=CONFIG["hidden_size"],
        lstm_layers=CONFIG["lstm_layers"],
        dropout=CONFIG["dropout"]
    ).to(DEVICE)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Model parameters:", f"{parameter_count:,}")

    # --------------------------------------------------
    # LOSS / OPTIMIZER
    # --------------------------------------------------

    criterion = nn.CTCLoss(
        blank=vocabulary.blank_index,
        reduction="mean",
        zero_infinity=False
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=False
    )

    # --------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------

    best_cer = float("inf")

    epochs_without_improvement = 0

    for epoch in range(1, CONFIG["epochs"] + 1):

        print("\n" + "=" * 60)

        print(
            f"EPOCH {epoch}/{CONFIG['epochs']}"
        )

        print("=" * 60)

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            vocabulary
        )

        (
            val_loss,
            val_cer,
            references,
            predictions
        ) = validate(
            model,
            val_loader,
            criterion,
            vocabulary
        )

        scheduler.step(val_cer)

        current_lr = optimizer.param_groups[0]["lr"]

        memory_gb = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print(f"Train loss: {train_loss:.4f}")

        print(f"Validation loss: {val_loss:.4f}")

        print(f"Validation CER: {val_cer:.4f}")

        print(f"Validation accuracy proxy: {(1-val_cer)*100:.2f}%")

        print(f"Learning rate: {current_lr:.7f}")

        print(f"Peak GPU memory: {memory_gb:.2f} GB")

        # TensorBoard metrics.

        writer.add_scalar(
            "Loss/Train",
            train_loss,
            epoch
        )

        writer.add_scalar(
            "Loss/Validation",
            val_loss,
            epoch
        )

        writer.add_scalar(
            "CER/Validation",
            val_cer,
            epoch
        )

        writer.add_scalar(
            "Learning_Rate",
            current_lr,
            epoch
        )

        writer.add_scalar(
            "GPU/Peak_Memory_GB",
            memory_gb,
            epoch
        )

        # Show a few examples.

        print("\nPREDICTION SAMPLES")

        for reference, prediction in list(
            zip(references, predictions)
        )[:5]:

            print("TRUE:", reference)
            print("PRED:", prediction)
            print("-" * 40)

        # Save latest checkpoint.

        save_checkpoint(
            CHECKPOINT_DIR / "last.pt",
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_cer,
            vocabulary
        )

        # Save best model according to validation CER.

        if val_cer < best_cer:

            best_cer = val_cer

            epochs_without_improvement = 0

            save_checkpoint(
                CHECKPOINT_DIR / "best.pt",
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_cer,
                vocabulary
            )

            print("\nBEST CHECKPOINT UPDATED")

        else:

            epochs_without_improvement += 1

        # Early stopping.

        if (
            epochs_without_improvement
            >= CONFIG["early_stopping_patience"]
        ):

            print("\nEarly stopping triggered.")

            break

    writer.close()

    print("\n" + "=" * 60)

    print("TRAINING COMPLETED")

    print("Best validation CER:", best_cer)

    print(
        "Final GPU memory:",
        round(
            torch.cuda.max_memory_allocated() / 1024**3,
            2
        ),
        "GB"
    )

    print("Best model:", CHECKPOINT_DIR / "best.pt")

    print("=" * 60)


if __name__ == "__main__":

    main()

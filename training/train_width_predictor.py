
from pathlib import Path
import sys
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.style_encoder import WriterStyleEncoder
from models.width_predictor import HandwritingWidthPredictor

from training.data_loader import CharacterVocabulary
from training.episodes import create_episode_loader

from generation.content_renderer import render_text_line


# ==================================================
# CONFIGURATION
# ==================================================

CONFIG = {

    "epochs": 20,

    "batch_size": 4,

    "num_references": 5,

    "episodes_per_writer": 4,

    "cross_form_probability": 0.5,

    "learning_rate": 3e-4,

    "weight_decay": 1e-4,

    "gradient_clip": 1.0,

    "early_stopping_patience": 5,

    "seed": 42
}

DEVICE = torch.device("cuda")

STYLE_CHECKPOINT = (
    ROOT / "checkpoints/style_encoder/best.pt"
)

TRAIN_CSV = (
    ROOT / "data/processed/train_preprocessed.csv"
)

VAL_CSV = (
    ROOT / "data/processed/validation1_preprocessed.csv"
)

OUTPUT_DIR = ROOT / "checkpoints/width_predictor"

LOG_DIR = ROOT / "logs/width_predictor"


# ==================================================
# REPRODUCIBILITY
# ==================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)


# ==================================================
# LOAD FROZEN STYLE ENCODER
# ==================================================

def load_style_encoder():

    checkpoint = torch.load(
        STYLE_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    writer_mapping = checkpoint["writer_to_label"]

    model = WriterStyleEncoder(
        num_writers=len(writer_mapping),
        embedding_dim=config["embedding_dim"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    for parameter in model.parameters():

        parameter.requires_grad_(False)

    print("\nSTYLE ENCODER LOADED")

    print("Embedding size:", config["embedding_dim"])

    print("Parameters frozen:", True)

    return model


# ==================================================
# EXTRACT WRITER EMBEDDING
# ==================================================

@torch.inference_mode()
def extract_writer_embedding(
    style_model,
    support_images,
    support_widths
):

    batch_size, references, channels, height, width = (
        support_images.shape
    )

    # B x K x 1 x 64 x 512
    # ->
    # (B*K) x 1 x 64 x 512

    images = support_images.reshape(
        batch_size * references,
        channels,
        height,
        width
    )

    widths = support_widths.reshape(-1)

    images = images.to(
        DEVICE,
        non_blocking=True
    )

    widths = widths.to(
        DEVICE,
        non_blocking=True
    )

    embeddings = style_model.encode(
        images,
        widths
    )

    embeddings = embeddings.reshape(
        batch_size,
        references,
        -1
    )

    # Initial aggregation: mean pooling.

    style_embedding = embeddings.mean(
        dim=1
    )

    style_embedding = F.normalize(
        style_embedding,
        p=2,
        dim=1
    )

    return style_embedding


# ==================================================
# NATURAL CONTENT WIDTHS
# ==================================================

def calculate_content_widths(texts):

    widths = []

    for text in texts:

        _, width = render_text_line(text)

        widths.append(width)

    return torch.tensor(
        widths,
        dtype=torch.float32,
        device=DEVICE
    )


# ==================================================
# BATCH FORWARD PASS
# ==================================================

def prepare_batch(
    batch,
    style_model,
    model
):

    tokens = batch["text_tokens"].to(
        DEVICE,
        non_blocking=True
    )

    lengths = batch["text_lengths"]

    target_widths = batch["target_widths"].to(
        DEVICE,
        non_blocking=True
    ).float()

    content_widths = calculate_content_widths(
        batch["texts"]
    )

    word_counts = torch.tensor(
        [
            len(text.split())
            for text in batch["texts"]
        ],
        dtype=torch.float32,
        device=DEVICE
    )

    style_embedding = extract_writer_embedding(
        style_model,
        batch["support_images"],
        batch["support_widths"]
    )

    prediction = model(
        tokens=tokens,
        lengths=lengths,
        style_embedding=style_embedding,
        content_widths=content_widths,
        word_counts=word_counts
    )

    target_ratio = torch.log(
        target_widths / content_widths.clamp(min=1)
    )

    return (
        prediction,
        target_ratio,
        target_widths,
        content_widths
    )


# ==================================================
# TRAINING EPOCH
# ==================================================

def train_epoch(
    model,
    style_model,
    loader,
    dataset,
    optimizer,
    epoch
):

    dataset.set_epoch(epoch)

    model.train()

    # Keep normalization-freezing behaviour in the
    # pretrained style model.

    style_model.eval()

    total_loss = 0.0

    total_samples = 0

    progress = tqdm(
        loader,
        desc=f"Width training {epoch + 1}"
    )

    for batch in progress:

        optimizer.zero_grad(
            set_to_none=True
        )

        (
            prediction,
            target_ratio,
            target_widths,
            content_widths
        ) = prepare_batch(
            batch,
            style_model,
            model
        )

        loss = F.smooth_l1_loss(
            prediction,
            target_ratio,
            beta=0.1
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite width prediction loss"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            CONFIG["gradient_clip"],
            error_if_nonfinite=True
        )

        optimizer.step()

        batch_size = target_widths.shape[0]

        total_loss += loss.item() * batch_size

        total_samples += batch_size

        progress.set_postfix(
            loss=f"{loss.item():.5f}"
        )

    return total_loss / max(total_samples, 1)


# ==================================================
# VALIDATION
# ==================================================

@torch.inference_mode()
def validate(
    model,
    style_model,
    loader
):

    model.eval()

    style_model.eval()

    predictions = []
    targets = []
    baselines = []

    for batch in tqdm(
        loader,
        desc="Width validation",
        leave=False
    ):

        (
            predicted_ratio,
            target_ratio,
            target_widths,
            content_widths
        ) = prepare_batch(
            batch,
            style_model,
            model
        )

        predicted_widths = (
            content_widths * torch.exp(
                predicted_ratio.clamp(-2, 2)
            )
        ).round()

        baseline_widths = content_widths

        predictions.extend(
            predicted_widths.cpu().tolist()
        )

        targets.extend(
            target_widths.cpu().tolist()
        )

        baselines.extend(
            baseline_widths.cpu().tolist()
        )

    predictions = np.asarray(predictions)

    targets = np.asarray(targets)

    baselines = np.asarray(baselines)

    mae = np.mean(
        np.abs(predictions - targets)
    )

    mape = np.mean(
        np.abs(predictions - targets)
        / np.maximum(targets, 1)
    ) * 100

    baseline_mae = np.mean(
        np.abs(baselines - targets)
    )

    baseline_mape = np.mean(
        np.abs(baselines - targets)
        / np.maximum(targets, 1)
    ) * 100

    return {

        "mae": float(mae),

        "mape": float(mape),

        "baseline_mae": float(baseline_mae),

        "baseline_mape": float(baseline_mape)

    }


# ==================================================
# SAVE CHECKPOINT
# ==================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_mape
):

    torch.save({

        "epoch": epoch,

        "text_encoder_state_dict":
            model.text_encoder.state_dict(),

        "regressor_state_dict":
            model.regressor.state_dict(),

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "best_validation_mape":
            best_mape,

        "config": CONFIG,

        "model_name":
            "InkMorph-WidthPredictor-v1"

    }, path)


# ==================================================
# MAIN
# ==================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable")

    set_seed(CONFIG["seed"])

    OUTPUT_DIR.mkdir(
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

    # ------------------------------------------------
    # VOCABULARY
    # ------------------------------------------------

    vocabulary = CharacterVocabulary.load()

    # ------------------------------------------------
    # STYLE ENCODER
    # ------------------------------------------------

    style_model = load_style_encoder()

    # ------------------------------------------------
    # EPISODIC TRAINING DATA
    # ------------------------------------------------

    train_dataset, train_loader = create_episode_loader(

        TRAIN_CSV,

        vocabulary,

        num_references=CONFIG["num_references"],

        batch_size=CONFIG["batch_size"],

        training=True,

        shuffle=True,

        mode="mixed",

        cross_form_probability=CONFIG[
            "cross_form_probability"
        ],

        episodes_per_writer=CONFIG[
            "episodes_per_writer"
        ],

        seed=CONFIG["seed"]
    )

    # ------------------------------------------------
    # STRICT CROSS-FORM VALIDATION
    # ------------------------------------------------

    val_dataset, val_loader = create_episode_loader(

        VAL_CSV,

        vocabulary,

        num_references=CONFIG["num_references"],

        batch_size=CONFIG["batch_size"],

        training=False,

        shuffle=False,

        mode="cross_form",

        seed=CONFIG["seed"]
    )

    # ------------------------------------------------
    # MODEL
    # ------------------------------------------------

    model = HandwritingWidthPredictor(
        vocab_size=len(vocabulary),
        embedding_dim=96,
        hidden_size=128,
        lstm_layers=2,
        dropout=0.2,
        style_dim=256
    ).to(DEVICE)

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

    print("\n" + "=" * 60)

    print("INKMORPH WIDTH PREDICTOR TRAINING")

    print("=" * 60)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Training episodes:", len(train_dataset))

    print("Validation episodes:", len(val_dataset))

    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad)
    )

    # ------------------------------------------------
    # TRAINING LOOP
    # ------------------------------------------------

    best_mape = float("inf")

    patience = 0

    for epoch in range(CONFIG["epochs"]):

        train_loss = train_epoch(
            model,
            style_model,
            train_loader,
            train_dataset,
            optimizer,
            epoch
        )

        metrics = validate(
            model,
            style_model,
            val_loader
        )

        val_mape = metrics["mape"]

        scheduler.step(val_mape)

        learning_rate = optimizer.param_groups[0]["lr"]

        print("\n" + "=" * 55)

        print(f"EPOCH {epoch + 1}/{CONFIG['epochs']}")

        print(f"Training loss: {train_loss:.6f}")

        print(f"Validation MAE: {metrics['mae']:.2f} pixels")

        print(f"Validation MAPE: {val_mape:.2f}%")

        print(
            f"Natural-width baseline MAPE: "
            f"{metrics['baseline_mape']:.2f}%"
        )

        print("Learning rate:", learning_rate)

        writer.add_scalar(
            "Loss/Train",
            train_loss,
            epoch + 1
        )

        writer.add_scalar(
            "Width/Validation_MAE",
            metrics["mae"],
            epoch + 1
        )

        writer.add_scalar(
            "Width/Validation_MAPE",
            val_mape,
            epoch + 1
        )

        writer.add_scalar(
            "Width/Baseline_MAPE",
            metrics["baseline_mape"],
            epoch + 1
        )

        # Latest checkpoint.

        save_checkpoint(
            OUTPUT_DIR / "last.pt",
            model,
            optimizer,
            scheduler,
            epoch + 1,
            best_mape
        )

        # Best checkpoint.

        if val_mape < best_mape:

            best_mape = val_mape

            patience = 0

            save_checkpoint(
                OUTPUT_DIR / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch + 1,
                best_mape
            )

            print("BEST WIDTH CHECKPOINT UPDATED")

        else:

            patience += 1

        if patience >= CONFIG["early_stopping_patience"]:

            print("\nEarly stopping.")

            break

    writer.close()

    print("\n" + "=" * 60)

    print("WIDTH PREDICTOR TRAINING COMPLETED")

    print("Best validation MAPE:", f"{best_mape:.2f}%")

    print("Best checkpoint:", OUTPUT_DIR / "best.pt")

    print("=" * 60)


if __name__ == "__main__":
    main()

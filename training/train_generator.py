
from pathlib import Path
import sys
import random

import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter


# ==================================================
# PROJECT IMPORTS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.style_encoder import WriterStyleEncoder

from models.conditional_cvae import ConditionalHandwritingCVAE

from training.data_loader import CharacterVocabulary

from training.episodes import create_episode_loader

from generation.content_renderer import render_content_batch


# ==================================================
# CONFIGURATION
# ==================================================

CONFIG = {

    "epochs": 10,

    "batch_size": 2,

    "num_references": 5,

    "episodes_per_writer": 4,

    "cross_form_probability": 0.5,

    "latent_dim": 64,

    "style_dim": 256,

    "learning_rate_generator": 1e-4,

    "learning_rate_text": 5e-5,

    "weight_decay": 1e-4,

    "max_kl_weight": 0.01,

    "kl_warmup_epochs": 10,

    "ink_weight": 4.0,

    "gradient_clip": 1.0,

    "early_stopping_patience": 5,

    "seed": 42

}


DEVICE = torch.device("cuda")

VOCAB_PATH = ROOT / "data/processed/vocab.json"

STYLE_CHECKPOINT = (
    ROOT / "checkpoints/style_encoder/best.pt"
)

WIDTH_CHECKPOINT = (
    ROOT / "checkpoints/width_predictor/best.pt"
)

TRAIN_CSV = (
    ROOT / "data/processed/train_preprocessed.csv"
)

VAL_CSV = (
    ROOT / "data/processed/validation1_preprocessed.csv"
)

CHECKPOINT_DIR = (
    ROOT / "checkpoints/generator"
)

LOG_DIR = (
    ROOT / "logs/generator"
)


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

    print("Embedding dimensions:", config["embedding_dim"])

    print("Parameters frozen: True")

    return model


# ==================================================
# BUILD GENERATOR
# ==================================================

def build_generator(vocabulary):

    width_checkpoint = torch.load(
        WIDTH_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model = ConditionalHandwritingCVAE(
        vocab_size=len(vocabulary),
        style_dim=CONFIG["style_dim"],
        latent_dim=CONFIG["latent_dim"],
        embedding_dim=96,
        text_hidden_size=128,
        text_layers=2
    )

    # Transfer the text encoder that has already
    # learned contextual representations during
    # width-prediction training.

    model.text_encoder.load_state_dict(
        width_checkpoint["text_encoder_state_dict"]
    )

    print("Pretrained BiLSTM weights transferred.")

    return model.to(DEVICE)


# ==================================================
# EXTRACT WRITER STYLE
# ==================================================

@torch.inference_mode()
def extract_writer_style(
    style_model,
    support_images,
    support_widths
):

    B, K, C, H, W = support_images.shape

    images = support_images.reshape(
        B * K,
        C,
        H,
        W
    ).to(
        DEVICE,
        non_blocking=True
    )

    widths = support_widths.reshape(
        -1
    ).to(
        DEVICE,
        non_blocking=True
    )

    embeddings = style_model.encode(
        images,
        widths
    )

    embeddings = embeddings.reshape(
        B,
        K,
        -1
    )

    # Five-reference baseline: mean pooling.

    style = embeddings.mean(dim=1)

    style = F.normalize(
        style,
        p=2,
        dim=1
    )

    return style


# ==================================================
# RECONSTRUCTION LOSS
# ==================================================

def reconstruction_loss(
    generated,
    target,
    target_widths,
    ink_weight=4.0
):

    """
    White background = 1
    Dark ink = 0

    Give darker handwriting pixels greater importance.
    Ignore right-side batch padding.
    """

    B, C, H, W = target.shape

    target_widths = target_widths.to(
        target.device
    )

    positions = torch.arange(
        W,
        device=target.device
    )

    valid_mask = (
        positions.unsqueeze(0)
        <
        target_widths.unsqueeze(1)
    )

    valid_mask = valid_mask[
        :,
        None,
        None,
        :
    ].expand_as(target)

    pixel_weights = (
        1.0
        + ink_weight * (1.0 - target)
    )

    weighted_difference = (
        (generated - target).abs()
        * pixel_weights
        * valid_mask
    )

    denominator = (
        pixel_weights * valid_mask
    ).sum().clamp(min=1.0)

    weighted_loss = (
        weighted_difference.sum()
        / denominator
    )

    # Also report ordinary masked L1.

    plain_denominator = (
        valid_mask.sum().clamp(min=1)
    )

    plain_loss = (
        (generated - target).abs()
        * valid_mask
    ).sum() / plain_denominator

    return weighted_loss, plain_loss


# ==================================================
# KL WEIGHT SCHEDULE
# ==================================================

def get_kl_weight(epoch):

    progress = min(
        epoch / CONFIG["kl_warmup_epochs"],
        1.0
    )

    return (
        CONFIG["max_kl_weight"]
        * progress
    )


# ==================================================
# PREPARE MODEL INPUTS
# ==================================================

def prepare_inputs(
    batch,
    style_model
):

    # Text tensors.

    tokens = batch["text_tokens"].to(
        DEVICE,
        non_blocking=True
    )

    text_lengths = batch["text_lengths"]

    # Ground-truth target.

    target_images = batch["target_images"].to(
        DEVICE,
        non_blocking=True
    )

    target_widths = batch["target_widths"].to(
        DEVICE,
        non_blocking=True
    )

    # Render content using natural font widths.

    content_images, content_widths = render_content_batch(
        batch["texts"]
    )

    content_images = content_images.to(
        DEVICE,
        non_blocking=True
    )

    content_widths = content_widths.to(
        DEVICE,
        non_blocking=True
    )

    # Extract five-shot writer style.

    style_embedding = extract_writer_style(
        style_model,
        batch["support_images"],
        batch["support_widths"]
    )

    return {

        "content_images": content_images,

        "content_widths": content_widths,

        "tokens": tokens,

        "text_lengths": text_lengths,

        "style_embedding": style_embedding,

        "target_widths": target_widths,

        "target_images": target_images

    }


# ==================================================
# TRAINING EPOCH
# ==================================================

def train_one_epoch(
    model,
    style_model,
    dataset,
    loader,
    optimizer,
    epoch
):

    model.train()

    style_model.eval()

    dataset.set_epoch(epoch - 1)

    beta = get_kl_weight(epoch)

    total_loss = 0.0

    total_reconstruction = 0.0

    total_plain_l1 = 0.0

    total_kl = 0.0

    total_samples = 0

    sampling_counts = {
        "standard": 0,
        "cross_form": 0
    }

    progress = tqdm(
        loader,
        desc=f"Generator epoch {epoch}"
    )

    for batch in progress:

        optimizer.zero_grad(
            set_to_none=True
        )

        inputs = prepare_inputs(
            batch,
            style_model
        )

        result = model(
            **inputs,
            sample_posterior=True
        )

        generated = result["reconstruction"]

        target = inputs["target_images"]

        # Foreground-weighted reconstruction.

        rec_loss, plain_l1 = reconstruction_loss(
            generated,
            target,
            inputs["target_widths"],
            ink_weight=CONFIG["ink_weight"]
        )

        # Conditional posterior-to-prior KL.

        kl_loss = model.kl_divergence(
            result["posterior_mu"],
            result["posterior_logvar"],
            result["prior_mu"],
            result["prior_logvar"]
        )

        loss = rec_loss + beta * kl_loss

        if not torch.isfinite(loss):

            raise RuntimeError(
                f"Non-finite generator loss: {loss.item()}"
            )

        loss.backward()

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=CONFIG["gradient_clip"],
            error_if_nonfinite=True
        )

        optimizer.step()

        batch_size = target.shape[0]

        total_loss += loss.item() * batch_size

        total_reconstruction += (
            rec_loss.item() * batch_size
        )

        total_plain_l1 += (
            plain_l1.item() * batch_size
        )

        total_kl += kl_loss.item() * batch_size

        total_samples += batch_size

        for mode in batch["sampling_modes"]:

            sampling_counts[mode] += 1

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            rec=f"{rec_loss.item():.4f}",
            kl=f"{kl_loss.item():.3f}",
            grad=f"{gradient_norm.item():.2f}"
        )

    return {

        "loss": total_loss / total_samples,

        "reconstruction": (
            total_reconstruction / total_samples
        ),

        "plain_l1": total_plain_l1 / total_samples,

        "kl": total_kl / total_samples,

        "beta": beta,

        "standard_episodes": sampling_counts["standard"],

        "cross_form_episodes": sampling_counts["cross_form"]

    }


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

    posterior_losses = []

    prior_losses = []

    kl_values = []

    for batch in tqdm(
        loader,
        desc="Generator validation",
        leave=False
    ):

        inputs = prepare_inputs(
            batch,
            style_model
        )

        # ------------------------------------------------
        # POSTERIOR RECONSTRUCTION
        # ------------------------------------------------

        posterior_result = model(
            **inputs,
            sample_posterior=False
        )

        posterior_rec, _ = reconstruction_loss(
            posterior_result["reconstruction"],
            inputs["target_images"],
            inputs["target_widths"],
            ink_weight=CONFIG["ink_weight"]
        )

        # ------------------------------------------------
        # PRIOR GENERATION
        # ------------------------------------------------

        prior_result = model.generate(

            content_images=inputs["content_images"],

            content_widths=inputs["content_widths"],

            tokens=inputs["tokens"],

            text_lengths=inputs["text_lengths"],

            style_embedding=inputs["style_embedding"],

            target_widths=inputs["target_widths"],

            sample=False

        )

        prior_rec, _ = reconstruction_loss(
            prior_result["reconstruction"],
            inputs["target_images"],
            inputs["target_widths"],
            ink_weight=CONFIG["ink_weight"]
        )

        kl = model.kl_divergence(
            posterior_result["posterior_mu"],
            posterior_result["posterior_logvar"],
            posterior_result["prior_mu"],
            posterior_result["prior_logvar"]
        )

        posterior_losses.append(
            posterior_rec.item()
        )

        prior_losses.append(
            prior_rec.item()
        )

        kl_values.append(
            kl.item()
        )

    return {

        "posterior_reconstruction": float(
            np.mean(posterior_losses)
        ),

        "prior_reconstruction": float(
            np.mean(prior_losses)
        ),

        "kl": float(
            np.mean(kl_values)
        )

    }


# ==================================================
# CHECKPOINT
# ==================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_validation_loss,
    vocabulary
):

    torch.save({

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "best_validation_loss": best_validation_loss,

        "vocabulary": vocabulary.characters,

        "config": CONFIG,

        "model_name": "InkMorph-Conditional-CVAE-v1"

    }, path)


# ==================================================
# MAIN
# ==================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable")

    set_seed(CONFIG["seed"])

    torch.backends.cudnn.benchmark = False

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
    # VOCABULARY
    # ------------------------------------------------

    vocabulary = CharacterVocabulary.load()

    # ------------------------------------------------
    # FROZEN STYLE ENCODER
    # ------------------------------------------------

    style_model = load_style_encoder()

    # ------------------------------------------------
    # GENERATOR
    # ------------------------------------------------

    model = build_generator(
        vocabulary
    )

    # ------------------------------------------------
    # TRAIN DATASET
    # ------------------------------------------------

    train_dataset, train_loader = create_episode_loader(

        csv_path=TRAIN_CSV,

        vocabulary=vocabulary,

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
    # VALIDATION DATASET
    # ------------------------------------------------

    val_dataset, val_loader = create_episode_loader(

        csv_path=VAL_CSV,

        vocabulary=vocabulary,

        num_references=CONFIG["num_references"],

        batch_size=CONFIG["batch_size"],

        training=False,

        shuffle=False,

        mode="standard",

        seed=CONFIG["seed"]

    )

    # ------------------------------------------------
    # OPTIMIZER
    # ------------------------------------------------

    text_parameters = list(
        model.text_encoder.parameters()
    )

    text_parameter_ids = {
        id(p) for p in text_parameters
    }

    generator_parameters = [
        p for p in model.parameters()
        if id(p) not in text_parameter_ids
    ]

    optimizer = torch.optim.AdamW(

        [
            {
                "params": text_parameters,
                "lr": CONFIG["learning_rate_text"]
            },

            {
                "params": generator_parameters,
                "lr": CONFIG["learning_rate_generator"]
            }
        ],

        weight_decay=CONFIG["weight_decay"]

    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

        optimizer,

        mode="min",

        factor=0.5,

        patience=2

    )

    # ------------------------------------------------
    # TRAINING INFORMATION
    # ------------------------------------------------

    print("\n" + "=" * 65)

    print("INKMORPH CONDITIONAL CVAE TRAINING")

    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Generator parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    print("Training episodes:", len(train_dataset))

    print("Validation episodes:", len(val_dataset))

    print("Batch size:", CONFIG["batch_size"])

    print("Precision: FP32")

    print("Maximum KL weight:", CONFIG["max_kl_weight"])

    # ------------------------------------------------
    # EPOCH LOOP
    # ------------------------------------------------

    best_validation_loss = float("inf")

    patience = 0

    for epoch in range(1, CONFIG["epochs"] + 1):

        torch.cuda.reset_peak_memory_stats()

        print("\n" + "=" * 65)

        print(f"EPOCH {epoch}/{CONFIG['epochs']}")

        print("=" * 65)

        # --------------------------------------------
        # TRAIN
        # --------------------------------------------

        train_metrics = train_one_epoch(

            model,

            style_model,

            train_dataset,

            train_loader,

            optimizer,

            epoch

        )

        # --------------------------------------------
        # VALIDATE
        # --------------------------------------------

        val_metrics = validate(
            model,
            style_model,
            val_loader
        )

        # Select best model based on PRIOR generation,
        # not posterior reconstruction.

        scheduler.step(
            val_metrics["prior_reconstruction"]
        )

        memory_gb = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        print("\nTRAINING METRICS")

        print(
            f"Training total loss: "
            f"{train_metrics['loss']:.5f}"
        )

        print(
            f"Training reconstruction: "
            f"{train_metrics['reconstruction']:.5f}"
        )

        print(
            f"Training plain L1: "
            f"{train_metrics['plain_l1']:.5f}"
        )

        print(
            f"Training KL: "
            f"{train_metrics['kl']:.5f}"
        )

        print(
            f"KL weight: "
            f"{train_metrics['beta']:.5f}"
        )

        print(
            "Standard episodes:",
            train_metrics["standard_episodes"]
        )

        print(
            "Cross-form episodes:",
            train_metrics["cross_form_episodes"]
        )

        print("\nVALIDATION METRICS")

        print(
            f"Posterior reconstruction: "
            f"{val_metrics['posterior_reconstruction']:.5f}"
        )

        print(
            f"Prior reconstruction: "
            f"{val_metrics['prior_reconstruction']:.5f}"
        )

        print(
            f"Validation KL: "
            f"{val_metrics['kl']:.5f}"
        )

        print(
            f"Peak GPU memory: {memory_gb:.2f} GB"
        )

        # --------------------------------------------
        # TENSORBOARD
        # --------------------------------------------

        writer.add_scalar(
            "Train/Total_Loss",
            train_metrics["loss"],
            epoch
        )

        writer.add_scalar(
            "Train/Reconstruction",
            train_metrics["reconstruction"],
            epoch
        )

        writer.add_scalar(
            "Train/Plain_L1",
            train_metrics["plain_l1"],
            epoch
        )

        writer.add_scalar(
            "Train/KL",
            train_metrics["kl"],
            epoch
        )

        writer.add_scalar(
            "Train/KL_Weight",
            train_metrics["beta"],
            epoch
        )

        writer.add_scalar(
            "Validation/Posterior_Reconstruction",
            val_metrics["posterior_reconstruction"],
            epoch
        )

        writer.add_scalar(
            "Validation/Prior_Reconstruction",
            val_metrics["prior_reconstruction"],
            epoch
        )

        writer.add_scalar(
            "Validation/KL",
            val_metrics["kl"],
            epoch
        )

        writer.add_scalar(
            "GPU/Peak_Memory_GB",
            memory_gb,
            epoch
        )

        # --------------------------------------------
        # SAVE LATEST
        # --------------------------------------------

        save_checkpoint(

            CHECKPOINT_DIR / "last.pt",

            model,

            optimizer,

            scheduler,

            epoch,

            best_validation_loss,

            vocabulary

        )

        # --------------------------------------------
        # SAVE BEST
        # --------------------------------------------

        current_loss = val_metrics[
            "prior_reconstruction"
        ]

        if current_loss < best_validation_loss:

            best_validation_loss = current_loss

            patience = 0

            save_checkpoint(

                CHECKPOINT_DIR / "best.pt",

                model,

                optimizer,

                scheduler,

                epoch,

                best_validation_loss,

                vocabulary

            )

            print("\nBEST GENERATOR CHECKPOINT UPDATED")

        else:

            patience += 1

        # --------------------------------------------
        # EARLY STOPPING
        # --------------------------------------------

        if patience >= CONFIG["early_stopping_patience"]:

            print("\nEarly stopping triggered.")

            break

    writer.close()

    # ------------------------------------------------
    # FINAL REPORT
    # ------------------------------------------------

    print("\n" + "=" * 65)

    print("INKMORPH GENERATOR TRAINING COMPLETED")

    print("Best validation prior loss:", best_validation_loss)

    print(
        "Best checkpoint:",
        CHECKPOINT_DIR / "best.pt"
    )

    print(
        "Peak GPU memory:",
        round(
            torch.cuda.max_memory_allocated()
            / 1024**3,
            2
        ),
        "GB"
    )

    print("=" * 65)


if __name__ == "__main__":

    main()

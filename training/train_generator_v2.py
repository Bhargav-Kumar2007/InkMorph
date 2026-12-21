
from pathlib import Path
import sys
import random

import numpy as np
import torch
import torch.nn.functional as F

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter


# ============================================================
# PROJECT IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.style_encoder import WriterStyleEncoder
from models.conditional_cvae import ConditionalHandwritingCVAE
from models.crnn import CRNN

from training.data_loader import CharacterVocabulary
from training.episodes import create_episode_loader

from training.generator_losses import (
    reconstruction_loss,
    recognition_loss,
    extract_reference_style,
    extract_generated_style,
    style_consistency_loss,
    edge_loss
)

from generation.content_renderer import render_content_batch


# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {

    "epochs": 15,

    "batch_size": 2,

    "num_references": 5,

    "episodes_per_writer": 4,

    "cross_form_probability": 0.5,

    "latent_dim": 64,

    "style_dim": 256,

    "learning_rate_generator": 1e-4,

    "learning_rate_text": 5e-5,

    "weight_decay": 1e-4,

    "reconstruction_weight": 1.0,

    "edge_weight": 0.50,

    "max_ctc_weight": 0.05,

    "max_style_weight": 0.10,

    "kl_weight": 0.001,

    "kl_warmup_epochs": 3,

    "ink_weight": 4.0,

    "gradient_clip": 1.0,

    "early_stopping_patience": 6,

    "seed": 42
}


DEVICE = torch.device("cuda")

VOCAB_PATH = ROOT / "data/processed/vocab.json"

STYLE_CHECKPOINT = (
    ROOT / "checkpoints/style_encoder/best.pt"
)

CRNN_CHECKPOINT = (
    ROOT / "checkpoints/crnn/best.pt"
)

V1_CHECKPOINT = (
    ROOT / "checkpoints/generator/best.pt"
)

TRAIN_CSV = (
    ROOT / "data/processed/train_preprocessed.csv"
)

VAL_CSV = (
    ROOT / "data/processed/validation1_preprocessed.csv"
)

CHECKPOINT_DIR = (
    ROOT / "checkpoints/generator_v2"
)

LOG_DIR = (
    ROOT / "logs/generator_v2"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)


# ============================================================
# LOSS WEIGHT SCHEDULE
# ============================================================

def get_loss_weights(epoch):

    # Phase 1: Reconstruction stabilization.

    if epoch <= 3:
        ctc_weight = 0.0
        style_weight = 0.0

    # Phase 2: Gradually introduce text recognition.

    elif epoch <= 8:

        progress = (epoch - 3) / 5.0

        ctc_weight = (
            CONFIG["max_ctc_weight"] * progress
        )

        style_weight = 0.0

    # Phase 3: Introduce writer-style consistency.

    else:

        ctc_weight = CONFIG["max_ctc_weight"]

        progress = (epoch - 8) / 7.0

        style_weight = (
            CONFIG["max_style_weight"] * progress
        )

    # Gradual KL warm-up.

    kl_weight = (
        CONFIG["kl_weight"]
        * min(
            epoch / CONFIG["kl_warmup_epochs"],
            1.0
        )
    )

    return {

        "reconstruction": CONFIG["reconstruction_weight"],

        "ctc": ctc_weight,

        "style": style_weight,

        "edge": CONFIG["edge_weight"],

        "kl": kl_weight

    }


# ============================================================
# CONDITIONAL KL PER DIMENSION
# ============================================================

def calculate_kl_dimensions(
    q_mu,
    q_logvar,
    p_mu,
    p_logvar
):

    q_var = torch.exp(q_logvar)

    p_var = torch.exp(p_logvar)

    kl = 0.5 * (

        p_logvar
        - q_logvar

        + (
            q_var
            + (q_mu - p_mu).pow(2)
        ) / p_var

        - 1.0

    )

    return kl.mean(dim=0)


# ============================================================
# LOAD FROZEN STYLE ENCODER
# ============================================================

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

    print("STYLE ENCODER LOADED")

    print("Parameters frozen.")

    return model


# ============================================================
# LOAD FROZEN CRNN
# ============================================================

def load_recognizer(vocabulary):

    checkpoint = torch.load(
        CRNN_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    model = CRNN(

        num_classes=len(vocabulary),

        hidden_size=config["hidden_size"],

        lstm_layers=config["lstm_layers"],

        dropout=config["dropout"]

    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    for parameter in model.parameters():

        parameter.requires_grad_(False)

    print("CRNN RECOGNIZER LOADED")

    print("Parameters frozen.")

    return model


# ============================================================
# LOAD V1 GENERATOR
# ============================================================

def load_generator(vocabulary):

    checkpoint = torch.load(
        V1_CHECKPOINT,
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

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    print("\nV1 GENERATOR LOADED")

    print("Initialization epoch:", checkpoint["epoch"])

    print("V1 validation prior loss:", checkpoint["best_validation_loss"])

    print("V1 checkpoint remains unchanged.")

    return model


# ============================================================
# PREPARE BATCH
# ============================================================

def prepare_batch(
    batch,
    style_model
):

    tokens = batch["text_tokens"].to(
        DEVICE,
        non_blocking=True
    )

    text_lengths = batch["text_lengths"]

    target = batch["target_images"].to(
        DEVICE,
        non_blocking=True
    )

    target_widths = batch["target_widths"].to(
        DEVICE,
        non_blocking=True
    )

    # Natural-width printed content guide.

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

    # Five reference lines -> writer embedding.

    style_embedding = extract_reference_style(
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

        "target_images": target

    }


# ============================================================
# GENERATOR FORWARD + LOSS
# ============================================================

def calculate_generator_losses(
    generator,
    recognizer,
    style_model,
    batch,
    weights,
    training=True
):

    inputs = prepare_batch(
        batch,
        style_model
    )

    result = generator(
        **inputs,
        sample_posterior=True
    )

    generated = result["reconstruction"]

    target = inputs["target_images"]

    target_widths = inputs["target_widths"]

    # --------------------------------------------------------
    # RECONSTRUCTION
    # --------------------------------------------------------

    rec = reconstruction_loss(
        generated,
        target,
        target_widths,
        ink_weight=CONFIG["ink_weight"]
    )

    # --------------------------------------------------------
    # EDGE
    # --------------------------------------------------------

    edges = edge_loss(
        generated,
        target,
        target_widths
    )

    # --------------------------------------------------------
    # KL
    # --------------------------------------------------------

    kl = generator.kl_divergence(

        result["posterior_mu"],

        result["posterior_logvar"],

        result["prior_mu"],

        result["prior_logvar"]

    )

    kl_dimensions = calculate_kl_dimensions(

        result["posterior_mu"],

        result["posterior_logvar"],

        result["prior_mu"],

        result["prior_logvar"]

    )

    # --------------------------------------------------------
    # CTC
    # --------------------------------------------------------

    if weights["ctc"] > 0:

        ctc = recognition_loss(

            recognizer=recognizer,

            generated=generated,

            tokens=inputs["tokens"],

            text_lengths=inputs["text_lengths"],

            target_widths=target_widths

        )

    else:

        ctc = generated.new_zeros(())

    # --------------------------------------------------------
    # STYLE CONSISTENCY
    # --------------------------------------------------------

    if weights["style"] > 0:

        # Important: this forward is differentiable
        # with respect to generated image pixels.

        generated_style = extract_generated_style(

            style_model,

            generated,

            target_widths

        )

        style = style_consistency_loss(

            generated_style,

            inputs["style_embedding"]

        )

    else:

        style = generated.new_zeros(())

    # --------------------------------------------------------
    # COMBINED OBJECTIVE
    # --------------------------------------------------------

    total = (

        weights["reconstruction"] * rec

        + weights["ctc"] * ctc

        + weights["style"] * style

        + weights["edge"] * edges

        + weights["kl"] * kl

    )

    if not torch.isfinite(total):

        raise RuntimeError(
            "Non-finite total generator loss. "
            f"Batch: {batch['target_line_ids']}"
        )

    metrics = {

        "total": total,

        "reconstruction": rec,

        "ctc": ctc,

        "style": style,

        "edge": edges,

        "kl": kl,

        "kl_active_dimensions": (
            kl_dimensions > 0.01
        ).sum().float()

    }

    return total, metrics


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    generator,
    recognizer,
    style_model,
    dataset,
    loader,
    optimizer,
    epoch
):

    generator.train()

    recognizer.eval()

    style_model.eval()

    dataset.set_epoch(epoch - 1)

    weights = get_loss_weights(epoch)

    optimizer.zero_grad(set_to_none=True)

    totals = {

        "total": 0.0,

        "reconstruction": 0.0,

        "ctc": 0.0,

        "style": 0.0,

        "edge": 0.0,

        "kl": 0.0,

        "kl_active_dimensions": 0.0

    }

    total_samples = 0

    sampling_counts = {
        "standard": 0,
        "cross_form": 0
    }

    progress = tqdm(
        loader,
        desc=f"Generator v2 epoch {epoch}"
    )

    for batch in progress:

        optimizer.zero_grad(set_to_none=True)

        total_loss, metrics = calculate_generator_losses(

            generator,

            recognizer,

            style_model,

            batch,

            weights,

            training=True

        )

        total_loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(

            generator.parameters(),

            max_norm=CONFIG["gradient_clip"],

            error_if_nonfinite=True

        )

        optimizer.step()

        batch_size = len(batch["texts"])

        total_samples += batch_size

        for name, value in metrics.items():

            totals[name] += value.detach().item() * batch_size

        for mode in batch["sampling_modes"]:

            sampling_counts[mode] += 1

        progress.set_postfix(

            loss=f"{total_loss.item():.4f}",

            rec=f"{metrics['reconstruction'].item():.4f}",

            ctc=f"{metrics['ctc'].item():.3f}",

            style=f"{metrics['style'].item():.3f}",

            grad=f"{grad_norm.item():.2f}"

        )

    averages = {

        name: value / max(total_samples, 1)

        for name, value in totals.items()

    }

    averages["standard_episodes"] = sampling_counts["standard"]

    averages["cross_form_episodes"] = sampling_counts["cross_form"]

    averages["weights"] = weights

    return averages


# ============================================================
# VALIDATION
# ============================================================

@torch.inference_mode()
def validate(
    generator,
    recognizer,
    style_model,
    loader
):

    generator.eval()

    recognizer.eval()

    style_model.eval()

    metric_names = [

        "prior_reconstruction",

        "posterior_reconstruction",

        "ctc",

        "style",

        "edge",

        "kl",

        "kl_active_dimensions"

    ]

    totals = {
        name: 0.0
        for name in metric_names
    }

    total_samples = 0

    for batch in tqdm(
        loader,
        desc="Generator v2 validation",
        leave=False
    ):

        inputs = prepare_batch(
            batch,
            style_model
        )

        target = inputs["target_images"]

        target_widths = inputs["target_widths"]

        batch_size = target.shape[0]

        # ----------------------------------------------------
        # POSTERIOR PATH
        # ----------------------------------------------------

        posterior_result = generator(

            **inputs,

            sample_posterior=False

        )

        posterior_rec = reconstruction_loss(

            posterior_result["reconstruction"],

            target,

            target_widths,

            ink_weight=CONFIG["ink_weight"]

        )

        kl = generator.kl_divergence(

            posterior_result["posterior_mu"],

            posterior_result["posterior_logvar"],

            posterior_result["prior_mu"],

            posterior_result["prior_logvar"]

        )

        kl_dimensions = calculate_kl_dimensions(

            posterior_result["posterior_mu"],

            posterior_result["posterior_logvar"],

            posterior_result["prior_mu"],

            posterior_result["prior_logvar"]

        )

        # ----------------------------------------------------
        # PRIOR PATH
        # ----------------------------------------------------

        prior_result = generator.generate(

            content_images=inputs["content_images"],

            content_widths=inputs["content_widths"],

            tokens=inputs["tokens"],

            text_lengths=inputs["text_lengths"],

            style_embedding=inputs["style_embedding"],

            target_widths=target_widths,

            sample=False

        )

        prior_generated = prior_result["reconstruction"]

        prior_rec = reconstruction_loss(

            prior_generated,

            target,

            target_widths,

            ink_weight=CONFIG["ink_weight"]

        )

        # ----------------------------------------------------
        # RECOGNITION
        # ----------------------------------------------------

        ctc = recognition_loss(

            recognizer=recognizer,

            generated=prior_generated,

            tokens=inputs["tokens"],

            text_lengths=inputs["text_lengths"],

            target_widths=target_widths

        )

        # ----------------------------------------------------
        # STYLE
        # ----------------------------------------------------

        generated_style = extract_generated_style(

            style_model,

            prior_generated,

            target_widths

        )

        style = style_consistency_loss(

            generated_style,

            inputs["style_embedding"]

        )

        # ----------------------------------------------------
        # EDGE
        # ----------------------------------------------------

        edges = edge_loss(

            prior_generated,

            target,

            target_widths

        )

        # ----------------------------------------------------
        # ACCUMULATE
        # ----------------------------------------------------

        values = {

            "prior_reconstruction": prior_rec,

            "posterior_reconstruction": posterior_rec,

            "ctc": ctc,

            "style": style,

            "edge": edges,

            "kl": kl,

            "kl_active_dimensions": (
                kl_dimensions > 0.01
            ).sum().float()

        }

        for name, value in values.items():

            totals[name] += (
                value.item() * batch_size
            )

        total_samples += batch_size

    averages = {

        name: value / max(total_samples, 1)

        for name, value in totals.items()

    }

    # Fixed selection weights: independent of the
    # progressive training schedule.

    selection_score = (

        averages["prior_reconstruction"]

        + 0.05 * averages["ctc"]

        + 0.10 * averages["style"]

        + 0.50 * averages["edge"]

    )

    averages["selection_score"] = selection_score

    return averages


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    generator,
    optimizer,
    scheduler,
    epoch,
    best_score,
    metrics,
    vocabulary
):

    torch.save({

        "epoch": epoch,

        "model_state_dict": generator.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "best_validation_score": best_score,

        "validation_metrics": metrics,

        "vocabulary": vocabulary.characters,

        "config": CONFIG,

        "model_name": "InkMorph-Conditional-CVAE-v2",

        "source_checkpoint": str(V1_CHECKPOINT)

    }, path)


# ============================================================
# TENSORBOARD
# ============================================================

def log_metrics(
    writer,
    train_metrics,
    validation_metrics,
    epoch,
    learning_rates,
    memory_gb
):

    for name in [

        "total",

        "reconstruction",

        "ctc",

        "style",

        "edge",

        "kl",

        "kl_active_dimensions"

    ]:

        writer.add_scalar(

            f"Train/{name}",

            train_metrics[name],

            epoch

        )

    for name, value in validation_metrics.items():

        writer.add_scalar(

            f"Validation/{name}",

            value,

            epoch

        )

    writer.add_scalar(

        "Schedule/CTC_weight",

        train_metrics["weights"]["ctc"],

        epoch

    )

    writer.add_scalar(

        "Schedule/Style_weight",

        train_metrics["weights"]["style"],

        epoch

    )

    writer.add_scalar(

        "Schedule/KL_weight",

        train_metrics["weights"]["kl"],

        epoch

    )

    writer.add_scalar(

        "Learning_Rate/Generator",

        learning_rates[0],

        epoch

    )

    writer.add_scalar(

        "Learning_Rate/Text",

        learning_rates[1],

        epoch

    )

    writer.add_scalar(

        "GPU/Peak_Memory_GB",

        memory_gb,

        epoch

    )


# ============================================================
# MAIN
# ============================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable")

    set_seed(CONFIG["seed"])

    torch.backends.cudnn.benchmark = False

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

    # --------------------------------------------------------
    # VOCABULARY
    # --------------------------------------------------------

    vocabulary = CharacterVocabulary.load()

    # --------------------------------------------------------
    # FROZEN EVALUATORS
    # --------------------------------------------------------

    style_model = load_style_encoder()

    recognizer = load_recognizer(
        vocabulary
    )

    # --------------------------------------------------------
    # V1 INITIALIZATION
    # --------------------------------------------------------

    generator = load_generator(
        vocabulary
    )

    # --------------------------------------------------------
    # TRAIN DATASET
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # STRICT CROSS-FORM VALIDATION
    # --------------------------------------------------------

    val_dataset, val_loader = create_episode_loader(

        csv_path=VAL_CSV,

        vocabulary=vocabulary,

        num_references=CONFIG["num_references"],

        batch_size=CONFIG["batch_size"],

        training=False,

        shuffle=False,

        mode="cross_form",

        seed=CONFIG["seed"]

    )

    # --------------------------------------------------------
    # OPTIMIZER GROUPS
    # --------------------------------------------------------

    text_parameters = list(
        generator.text_encoder.parameters()
    )

    text_parameter_ids = {
        id(parameter)
        for parameter in text_parameters
    }

    other_parameters = [

        parameter
        for parameter in generator.parameters()

        if id(parameter) not in text_parameter_ids

    ]

    optimizer = torch.optim.AdamW(

        [

            {

                "params": other_parameters,

                "lr": CONFIG["learning_rate_generator"]

            },

            {

                "params": text_parameters,

                "lr": CONFIG["learning_rate_text"]

            }

        ],

        weight_decay=CONFIG["weight_decay"]

    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

        optimizer,

        mode="min",

        factor=0.5,

        patience=3

    )

    # --------------------------------------------------------
    # EXPERIMENT INFORMATION
    # --------------------------------------------------------

    parameters = sum(
        p.numel()
        for p in generator.parameters()
    )

    print("\n" + "=" * 70)

    print("INKMORPH CONDITIONAL CVAE V2")

    print("=" * 70)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Model parameters:", f"{parameters:,}")

    print("Training writers:", len(train_dataset.eligible_writers))

    print("Training episodes:", len(train_dataset))

    print("Validation writers:", len(val_dataset.eligible_writers))

    print("Validation episodes:", len(val_dataset))

    print("Batch size:", CONFIG["batch_size"])

    print("Precision: FP32")

    print("Style encoder: Frozen")

    print("CRNN recognizer: Frozen")

    print("Generator initialization: V1 best checkpoint")

    print("=" * 70)

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    best_score = float("inf")

    patience = 0

    for epoch in range(1, CONFIG["epochs"] + 1):

        torch.cuda.reset_peak_memory_stats()

        print("\n" + "=" * 70)

        print(f"EPOCH {epoch}/{CONFIG['epochs']}")

        print("=" * 70)

        # -----------------------------------------------
        # TRAIN
        # -----------------------------------------------

        train_metrics = train_one_epoch(

            generator,

            recognizer,

            style_model,

            train_dataset,

            train_loader,

            optimizer,

            epoch

        )

        # -----------------------------------------------
        # VALIDATION
        # -----------------------------------------------

        validation_metrics = validate(

            generator,

            recognizer,

            style_model,

            val_loader

        )

        selection_score = validation_metrics[
            "selection_score"
        ]

        scheduler.step(selection_score)

        learning_rates = [

            group["lr"]

            for group in optimizer.param_groups

        ]

        memory_gb = (

            torch.cuda.max_memory_allocated()

            / 1024**3

        )

        # -----------------------------------------------
        # PRINT REPORT
        # -----------------------------------------------

        print("\nTRAIN METRICS")

        print(
            f"Total loss: "
            f"{train_metrics['total']:.6f}"
        )

        print(
            f"Reconstruction: "
            f"{train_metrics['reconstruction']:.6f}"
        )

        print(
            f"CTC: "
            f"{train_metrics['ctc']:.6f}"
        )

        print(
            f"Style: "
            f"{train_metrics['style']:.6f}"
        )

        print(
            f"Edge: "
            f"{train_metrics['edge']:.6f}"
        )

        print(
            f"KL: "
            f"{train_metrics['kl']:.6f}"
        )

        print(
            "Active KL dimensions:",
            f"{train_metrics['kl_active_dimensions']:.0f}/64"
        )

        print(
            "Standard episodes:",
            train_metrics["standard_episodes"]
        )

        print(
            "Cross-form episodes:",
            train_metrics["cross_form_episodes"]
        )

        print("\nCURRENT LOSS WEIGHTS")

        for name, value in train_metrics["weights"].items():

            print(f"{name}: {value:.5f}")

        print("\nVALIDATION METRICS")

        for name, value in validation_metrics.items():

            print(f"{name}: {value:.6f}")

        print("\nOPTIMIZATION")

        print("Generator LR:", learning_rates[0])

        print("Text encoder LR:", learning_rates[1])

        print("Peak GPU memory:", f"{memory_gb:.2f} GB")

        # -----------------------------------------------
        # TENSORBOARD
        # -----------------------------------------------

        log_metrics(

            writer,

            train_metrics,

            validation_metrics,

            epoch,

            learning_rates,

            memory_gb

        )

        # -----------------------------------------------
        # SAVE LATEST
        # -----------------------------------------------

        save_checkpoint(

            CHECKPOINT_DIR / "last.pt",

            generator,

            optimizer,

            scheduler,

            epoch,

            best_score,

            validation_metrics,

            vocabulary

        )

        # -----------------------------------------------
        # SAVE BEST
        # -----------------------------------------------

        if selection_score < best_score:

            best_score = selection_score

            patience = 0

            save_checkpoint(

                CHECKPOINT_DIR / "best.pt",

                generator,

                optimizer,

                scheduler,

                epoch,

                best_score,

                validation_metrics,

                vocabulary

            )

            print("\nBEST GENERATOR V2 CHECKPOINT UPDATED")

        else:

            patience += 1

        # -----------------------------------------------
        # EARLY STOPPING
        # -----------------------------------------------

        if patience >= CONFIG["early_stopping_patience"]:

            print("\nEarly stopping triggered.")

            break

        # Stop if unexpected GPU memory pressure occurs.

        if memory_gb > 5.3:

            print(
                "\nWARNING: GPU memory usage is high. "
                "Consider reducing batch size."
            )

    writer.close()

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("INKMORPH GENERATOR V2 TRAINING COMPLETED")

    print("Best validation score:", best_score)

    print("Best checkpoint:", CHECKPOINT_DIR / "best.pt")

    print("Last checkpoint:", CHECKPOINT_DIR / "last.pt")

    print(
        "Peak GPU memory:",
        round(
            torch.cuda.max_memory_allocated() / 1024**3,
            3
        ),
        "GB"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

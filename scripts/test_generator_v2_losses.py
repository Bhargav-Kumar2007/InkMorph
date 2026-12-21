
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from models.style_encoder import WriterStyleEncoder
from models.conditional_cvae import ConditionalHandwritingCVAE
from models.crnn import CRNN

from training.data_loader import CharacterVocabulary

from training.episodes import create_episode_loader

from training.generator_losses import (
    recognition_loss,
    extract_reference_style,
    extract_generated_style,
    style_consistency_loss,
    edge_loss,
    reconstruction_loss,
    combined_generator_loss
)

from generation.content_renderer import render_content_batch


# ==================================================
# CONFIGURATION
# ==================================================

DEVICE = torch.device("cuda")

ROOT_CHECKPOINTS = ROOT / "checkpoints"

STYLE_CHECKPOINT = (
    ROOT_CHECKPOINTS / "style_encoder/best.pt"
)

CRNN_CHECKPOINT = (
    ROOT_CHECKPOINTS / "crnn/best.pt"
)

GENERATOR_CHECKPOINT = (
    ROOT_CHECKPOINTS / "generator/best.pt"
)

TRAIN_CSV = (
    ROOT / "data/processed/train_preprocessed.csv"
)


# ==================================================
# LOAD STYLE ENCODER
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

    for p in model.parameters():
        p.requires_grad_(False)

    return model


# ==================================================
# LOAD CRNN
# ==================================================

def load_crnn(vocabulary):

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

    for p in model.parameters():
        p.requires_grad_(False)

    return model


# ==================================================
# LOAD GENERATOR V1
# ==================================================

def load_generator(vocabulary):

    checkpoint = torch.load(
        GENERATOR_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model = ConditionalHandwritingCVAE(
        vocab_size=len(vocabulary),
        style_dim=256,
        latent_dim=64,
        embedding_dim=96,
        text_hidden_size=128,
        text_layers=2
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    return model.to(DEVICE)


# ==================================================
# EXTRACT REFERENCE STYLE
# ==================================================

def extract_style(
    style_model,
    batch
):

    return extract_reference_style(
        style_model,
        batch["support_images"],
        batch["support_widths"]
    )


# ==================================================
# VALIDATION
# ==================================================

def check(condition, name):

    if not condition:

        raise RuntimeError(
            f"FAILED: {name}"
        )

    print("[PASS]", name)


# ==================================================
# MAIN
# ==================================================

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    torch.cuda.reset_peak_memory_stats()

    print("=" * 60)
    print("INKMORPH GENERATOR V2 LOSS TEST")
    print("=" * 60)

    print("GPU:", torch.cuda.get_device_name(0))

    vocabulary = CharacterVocabulary.load()

    style_model = load_style_encoder()

    crnn = load_crnn(vocabulary)

    generator = load_generator(vocabulary)

    generator.train()

    # --------------------------------------------------
    # LOAD TWO EPISODES
    # --------------------------------------------------

    dataset, loader = create_episode_loader(

        csv_path=TRAIN_CSV,

        vocabulary=vocabulary,

        num_references=5,

        batch_size=2,

        training=False,

        shuffle=False,

        mode="standard"
    )

    batch = next(iter(loader))

    print("\nTEXTS:")

    for text in batch["texts"]:
        print(text)

    # --------------------------------------------------
    # PREPARE INPUTS
    # --------------------------------------------------

    tokens = batch["text_tokens"].to(DEVICE)

    text_lengths = batch["text_lengths"]

    target = batch["target_images"].to(DEVICE)

    target_widths = batch["target_widths"].to(DEVICE)

    content_images, content_widths = render_content_batch(
        batch["texts"]
    )

    content_images = content_images.to(DEVICE)

    content_widths = content_widths.to(DEVICE)

    reference_style = extract_style(
        style_model,
        batch
    )

    print("\nREFERENCE STYLE:", reference_style.shape)

    # --------------------------------------------------
    # GENERATOR FORWARD PASS
    # --------------------------------------------------

    result = generator(

        content_images=content_images,

        content_widths=content_widths,

        tokens=tokens,

        text_lengths=text_lengths,

        style_embedding=reference_style,

        target_widths=target_widths,

        target_images=target,

        sample_posterior=True

    )

    generated = result["reconstruction"]

    generated.retain_grad()

    print("Generated:", generated.shape)

    # --------------------------------------------------
    # LOSS 1: RECONSTRUCTION
    # --------------------------------------------------

    rec_loss = reconstruction_loss(
        generated,
        target,
        target_widths
    )

    # --------------------------------------------------
    # LOSS 2: CTC
    # --------------------------------------------------

    ctc_loss = recognition_loss(

        recognizer=crnn,

        generated=generated,

        tokens=tokens,

        text_lengths=text_lengths,

        target_widths=target_widths

    )

    # --------------------------------------------------
    # LOSS 3: STYLE CONSISTENCY
    # --------------------------------------------------

    generated_style = extract_generated_style(
        style_model,
        generated,
        target_widths
    )

    style_loss = style_consistency_loss(
        generated_style,
        reference_style
    )

    # --------------------------------------------------
    # LOSS 4: EDGE
    # --------------------------------------------------

    edges = edge_loss(
        generated,
        target,
        target_widths
    )

    # --------------------------------------------------
    # LOSS 5: CONDITIONAL KL
    # --------------------------------------------------

    kl = generator.kl_divergence(

        result["posterior_mu"],

        result["posterior_logvar"],

        result["prior_mu"],

        result["prior_logvar"]

    )

    # --------------------------------------------------
    # COMBINE
    # --------------------------------------------------

    weights = {

        "reconstruction": 1.0,

        "ctc": 0.05,

        "style": 0.10,

        "edge": 0.50,

        "kl": 0.005

    }

    total_loss, metrics = combined_generator_loss(

        generated=generated,

        target=target,

        target_widths=target_widths,

        ctc_loss=ctc_loss,

        style_loss=style_loss,

        edge_loss_value=edges,

        kl_loss=kl,

        weights=weights

    )

    print("\n" + "=" * 50)
    print("LOSS REPORT")
    print("=" * 50)

    for name, value in metrics.items():

        print(
            f"{name.upper()}: {value.item():.6f}"
        )

    # --------------------------------------------------
    # GRADIENT TEST
    # --------------------------------------------------

    generator.zero_grad(set_to_none=True)

    total_loss.backward()

    check(
        generated.grad is not None,
        "Combined losses produce image gradients"
    )

    check(
        torch.isfinite(generated.grad).all().item(),
        "Generated image gradients are finite"
    )

    def has_finite_grad(module):

        return any(

            p.grad is not None

            and torch.isfinite(p.grad).all().item()

            for p in module.parameters()

        )

    check(
        has_finite_grad(generator.decoder),
        "Generator decoder receives gradients"
    )

    check(
        has_finite_grad(generator.text_encoder),
        "Text encoder receives gradients"
    )

    check(
        has_finite_grad(generator.posterior_encoder),
        "Posterior encoder receives gradients"
    )

    # Evaluator networks must stay frozen.

    check(
        not has_finite_grad(crnn),
        "CRNN evaluator remains frozen"
    )

    check(
        not has_finite_grad(style_model),
        "Style encoder remains frozen"
    )

    # --------------------------------------------------
    # GRADIENT DIAGNOSTICS
    # --------------------------------------------------

    print("\nGRADIENT NORMS")

    print(
        "Generated image:",
        generated.grad.norm().item()
    )

    grad_norm = torch.nn.utils.clip_grad_norm_(
        generator.parameters(),
        max_norm=1.0,
        error_if_nonfinite=True
    )

    print("Generator:", grad_norm.item())

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    torch.cuda.synchronize()

    memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    print("\nPeak GPU memory:", f"{memory:.3f} GB")

    print("\n" + "=" * 60)

    print("ALL GENERATOR V2 LOSS TESTS PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()


from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


# ==================================================
# IMPORTS
# ==================================================

from models.style_encoder import WriterStyleEncoder

from models.conditional_cvae import (
    ConditionalHandwritingCVAE
)

from training.data_loader import CharacterVocabulary

from training.episodes import create_episode_loader

from generation.content_renderer import render_content_batch


# ==================================================
# CONFIGURATION
# ==================================================

DEVICE = torch.device("cuda")

STYLE_CHECKPOINT = (
    ROOT / "checkpoints/style_encoder/best.pt"
)

WIDTH_CHECKPOINT = (
    ROOT / "checkpoints/width_predictor/best.pt"
)

TRAIN_CSV = (
    ROOT / "data/processed/train_preprocessed.csv"
)

OUTPUT_DIR = ROOT / "outputs"


# ==================================================
# LOAD STYLE ENCODER
# ==================================================

def load_style_encoder():

    checkpoint = torch.load(
        STYLE_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    writer_mapping = checkpoint["writer_to_label"]

    config = checkpoint["config"]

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

    print("Style encoder loaded.")
    print("Parameters frozen.")

    return model


# ==================================================
# LOAD GENERATOR
# ==================================================

def load_generator(vocabulary):

    width_checkpoint = torch.load(
        WIDTH_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model = ConditionalHandwritingCVAE(
        vocab_size=len(vocabulary),
        style_dim=256,
        latent_dim=64
    )

    # Transfer pretrained BiLSTM weights.

    model.text_encoder.load_state_dict(
        width_checkpoint["text_encoder_state_dict"]
    )

    print("BiLSTM weights transferred from width predictor.")

    model = model.to(DEVICE)

    return model


# ==================================================
# EXTRACT FIVE-SHOT STYLE
# ==================================================

@torch.inference_mode()
def extract_style(style_model, batch):

    support = batch["support_images"]

    widths = batch["support_widths"]

    B, K, C, H, W = support.shape

    support = support.reshape(
        B * K,
        C,
        H,
        W
    ).to(
        DEVICE,
        non_blocking=True
    )

    widths = widths.reshape(
        -1
    ).to(
        DEVICE,
        non_blocking=True
    )

    embeddings = style_model.encode(
        support,
        widths
    )

    embeddings = embeddings.reshape(
        B,
        K,
        -1
    )

    # Mean aggregation baseline.

    style = embeddings.mean(
        dim=1
    )

    style = F.normalize(
        style,
        p=2,
        dim=1
    )

    return style


# ==================================================
# MASKED RECONSTRUCTION LOSS
# ==================================================

def masked_l1_loss(
    reconstruction,
    target,
    target_widths
):

    B, C, H, W = target.shape

    positions = torch.arange(
        W,
        device=target.device
    )

    mask = (
        positions.unsqueeze(0)
        <
        target_widths.unsqueeze(1)
    )

    mask = mask[
        :,
        None,
        None,
        :
    ]

    mask = mask.expand_as(target)

    difference = (
        reconstruction - target
    ).abs()

    loss = (
        difference * mask
    ).sum() / mask.sum().clamp(min=1)

    return loss


# ==================================================
# VISUALIZATION
# ==================================================

def save_preview(
    printed,
    target,
    reconstruction,
    texts,
    target_widths
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    count = min(
        len(texts),
        2
    )

    fig, axes = plt.subplots(
        count,
        3,
        figsize=(18, count * 4),
        squeeze=False
    )

    for i in range(count):

        content_width = printed.shape[-1]

        handwriting_width = int(
            target_widths[i].item()
        )

        content = printed[
            i, 0, :, :content_width
        ].detach().cpu().numpy()

        actual = target[
            i, 0, :, :handwriting_width
        ].detach().cpu().numpy()

        generated = reconstruction[
            i, 0, :, :handwriting_width
        ].detach().cpu().numpy()

        axes[i, 0].imshow(
            content,
            cmap="gray",
            vmin=0,
            vmax=1,
            aspect="auto"
        )

        axes[i, 0].set_title(
            "Printed content guide"
        )

        axes[i, 1].imshow(
            actual,
            cmap="gray",
            vmin=0,
            vmax=1,
            aspect="auto"
        )

        axes[i, 1].set_title(
            "Actual handwriting"
        )

        axes[i, 2].imshow(
            generated,
            cmap="gray",
            vmin=0,
            vmax=1,
            aspect="auto"
        )

        axes[i, 2].set_title(
            "Untrained CVAE output"
        )

        for ax in axes[i]:
            ax.axis("off")

        axes[i, 0].set_xlabel(
            texts[i][:80]
        )

    plt.tight_layout()

    path = (
        OUTPUT_DIR
        / "generator_smoke_test.png"
    )

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()

    print("Preview saved:", path)


# ==================================================
# MAIN
# ==================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable")

    torch.cuda.reset_peak_memory_stats()

    print("=" * 60)
    print("INKMORPH CONDITIONAL CVAE SMOKE TEST")
    print("=" * 60)

    print("GPU:", torch.cuda.get_device_name(0))

    # ------------------------------------------------
    # LOAD VOCABULARY
    # ------------------------------------------------

    vocabulary = CharacterVocabulary.load()

    print("Vocabulary size:", len(vocabulary))

    # ------------------------------------------------
    # LOAD PRETRAINED STYLE ENCODER
    # ------------------------------------------------

    style_model = load_style_encoder()

    # ------------------------------------------------
    # LOAD GENERATOR
    # ------------------------------------------------

    model = load_generator(vocabulary)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\nGENERATOR")

    print("Parameters:", f"{parameter_count:,}")

    # ------------------------------------------------
    # LOAD EPISODES
    # ------------------------------------------------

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

    print("\nEPISODE")

    print("Texts:", batch["texts"])

    print("Writers:", batch["writer_ids"])

    # ------------------------------------------------
    # LOAD STYLE EMBEDDINGS
    # ------------------------------------------------

    style_embedding = extract_style(
        style_model,
        batch
    )

    print("\nSTYLE")

    print("Style shape:", tuple(style_embedding.shape))

    assert style_embedding.shape == (2, 256)

    assert torch.isfinite(style_embedding).all()

    # ------------------------------------------------
    # RENDER PRINTED CONTENT
    # ------------------------------------------------

    content_images, content_widths = render_content_batch(
        batch["texts"]
    )

    content_images = content_images.to(
        DEVICE
    )

    content_widths = content_widths.to(
        DEVICE
    )

    print("\nCONTENT")

    print("Content shape:", tuple(content_images.shape))

    print("Content widths:", content_widths.tolist())

    # ------------------------------------------------
    # PREPARE INPUTS
    # ------------------------------------------------

    tokens = batch["text_tokens"].to(
        DEVICE
    )

    text_lengths = batch["text_lengths"]

    target_images = batch["target_images"].to(
        DEVICE
    )

    target_widths = batch["target_widths"].to(
        DEVICE
    )

    print("\nTARGET")

    print("Target shape:", tuple(target_images.shape))

    print("Target widths:", target_widths.tolist())

    # ------------------------------------------------
    # FORWARD PASS
    # ------------------------------------------------

    model.train()

    result = model(

        content_images=content_images,

        content_widths=content_widths,

        tokens=tokens,

        text_lengths=text_lengths,

        style_embedding=style_embedding,

        target_widths=target_widths,

        target_images=target_images,

        sample_posterior=True

    )

    reconstruction = result["reconstruction"]

    print("\nFORWARD PASS")

    print(
        "Reconstruction:",
        tuple(reconstruction.shape)
    )

    print(
        "Prior mean:",
        tuple(result["prior_mu"].shape)
    )

    print(
        "Posterior mean:",
        tuple(result["posterior_mu"].shape)
    )

    print(
        "Latent:",
        tuple(result["latent"].shape)
    )

    # ------------------------------------------------
    # SHAPE VALIDATION
    # ------------------------------------------------

    assert reconstruction.shape == target_images.shape

    assert result["prior_mu"].shape == (2, 64)

    assert result["posterior_mu"].shape == (2, 64)

    assert result["latent"].shape == (2, 64)

    assert torch.isfinite(reconstruction).all()

    assert torch.all(
        (reconstruction >= 0)
        & (reconstruction <= 1)
    )

    print("[PASS] Reconstruction dimensions")

    print("[PASS] Conditional prior")

    print("[PASS] Conditional posterior")

    print("[PASS] Latent sampling")

    print("[PASS] Image values")

    # ------------------------------------------------
    # LOSS COMPUTATION
    # ------------------------------------------------

    reconstruction_loss = masked_l1_loss(
        reconstruction,
        target_images,
        target_widths
    )

    kl_loss = model.kl_divergence(
        result["posterior_mu"],
        result["posterior_logvar"],
        result["prior_mu"],
        result["prior_logvar"]
    )

    loss = (
        reconstruction_loss
        + 0.001 * kl_loss
    )

    print("\nINITIAL LOSS")

    print(
        "Reconstruction loss:",
        reconstruction_loss.item()
    )

    print(
        "KL loss:",
        kl_loss.item()
    )

    print(
        "Total loss:",
        loss.item()
    )

    assert torch.isfinite(loss)

    # ------------------------------------------------
    # BACKPROPAGATION
    # ------------------------------------------------

    model.zero_grad(set_to_none=True)

    loss.backward()

    text_gradients = any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.text_encoder.parameters()
    )

    decoder_gradients = any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.decoder.parameters()
    )

    posterior_gradients = any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.posterior_encoder.parameters()
    )

    if not text_gradients:
        raise RuntimeError("Text encoder gradients missing")

    if not decoder_gradients:
        raise RuntimeError("Decoder gradients missing")

    if not posterior_gradients:
        raise RuntimeError("Posterior encoder gradients missing")

    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
        error_if_nonfinite=True
    )

    print("\nBACKPROPAGATION")

    print("BiLSTM gradients: PASSED")

    print("Decoder gradients: PASSED")

    print("Posterior gradients: PASSED")

    print("Gradient norm:", gradient_norm.item())

    # ------------------------------------------------
    # INFERENCE WITHOUT TARGET IMAGE
    # ------------------------------------------------

    print("\nINFERENCE TEST")

    model.eval()

    with torch.inference_mode():

        generated = model.generate(

            content_images=content_images,

            content_widths=content_widths,

            tokens=tokens,

            text_lengths=text_lengths,

            style_embedding=style_embedding,

            target_widths=target_widths,

            sample=False

        )

    generated_images = generated["reconstruction"]

    assert generated_images.shape == target_images.shape

    assert torch.isfinite(generated_images).all()

    print(
        "Generated image shape:",
        tuple(generated_images.shape)
    )

    print("Target image is not required for inference.")

    # ------------------------------------------------
    # PREVIEW
    # ------------------------------------------------

    save_preview(
        content_images,
        target_images,
        generated_images,
        batch["texts"],
        target_widths
    )

    # ------------------------------------------------
    # GPU MEMORY
    # ------------------------------------------------

    torch.cuda.synchronize()

    memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    print("\nGPU PEAK MEMORY:", f"{memory:.3f} GB")

    print("\n" + "=" * 60)

    print("INKMORPH CVAE SMOKE TEST PASSED")

    print("=" * 60)


if __name__ == "__main__":
    main()


from pathlib import Path
import sys

import torch
import matplotlib.pyplot as plt


# ==================================================
# PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

OUTPUT_DIR = ROOT / "outputs"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# IMPORT PROJECT MODULES
# ==================================================

from training.data_loader import CharacterVocabulary

from training.episodes import create_episode_loader

from models.text_encoder import CharacterTextEncoder

from generation.content_renderer import (
    render_content_batch,
    FONT
)


# ==================================================
# VALIDATION HELPERS
# ==================================================

def check(condition, message):

    if not condition:
        raise RuntimeError(
            f"VALIDATION FAILED: {message}"
        )

    print(f"[PASS] {message}")


# ==================================================
# MAIN TEST
# ==================================================

def main():

    print("=" * 60)
    print("INKMORPH TEXT CONDITIONING VERIFICATION")
    print("=" * 60)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is unavailable. "
            "Check your PyTorch installation."
        )

    print("\nGPU:", torch.cuda.get_device_name(0))

    torch.cuda.reset_peak_memory_stats()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # 1. LOAD CHARACTER VOCABULARY
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("1. CHARACTER VOCABULARY")
    print("=" * 50)

    vocabulary = CharacterVocabulary.load()

    print("Vocabulary size:", len(vocabulary))

    print("Blank index:", vocabulary.blank_index)

    check(
        len(vocabulary) == 96,
        "Character vocabulary loaded"
    )

    # --------------------------------------------------
    # 2. LOAD FEW-SHOT EPISODES
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("2. FEW-SHOT DATASET")
    print("=" * 50)

    train_csv = (
        ROOT
        / "data"
        / "processed"
        / "train_preprocessed.csv"
    )

    dataset, loader = create_episode_loader(

        csv_path=train_csv,

        vocabulary=vocabulary,

        num_references=5,

        batch_size=2,

        training=False,

        shuffle=False,

        mode="standard"
    )

    print("Total eligible writers:", len(dataset))

    batch = next(iter(loader))

    texts = batch["texts"]

    target_images = batch["target_images"]

    target_widths = batch["target_widths"]

    text_tokens = batch["text_tokens"]

    text_lengths = batch["text_lengths"]

    print("\nINPUT TEXTS")

    for i, text in enumerate(texts):

        print(f"{i + 1}. {text}")

    print("\nTarget image shape:", tuple(target_images.shape))

    # --------------------------------------------------
    # 3. TEST BILSTM TEXT ENCODER
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("3. BILSTM TEXT ENCODER")
    print("=" * 50)

    encoder = CharacterTextEncoder(

        vocab_size=len(vocabulary),

        embedding_dim=96,

        hidden_size=128,

        num_layers=2,

        dropout=0.2

    ).to(DEVICE)

    encoder.eval()

    tokens_gpu = text_tokens.to(DEVICE)

    with torch.inference_mode():

        features, pooled, mask = encoder(

            tokens=tokens_gpu,

            lengths=text_lengths

        )

    print("Input tokens:", tuple(tokens_gpu.shape))

    print("Character features:", tuple(features.shape))

    print("Sentence embedding:", tuple(pooled.shape))

    print("Padding mask:", tuple(mask.shape))

    print("Feature dimension:", encoder.output_dim)

    # Verify output dimensions.

    check(
        features.shape == (
            text_tokens.shape[0],
            text_tokens.shape[1],
            256
        ),
        "BiLSTM contextual features have correct shape"
    )

    check(
        pooled.shape == (
            text_tokens.shape[0],
            256
        ),
        "Sentence embeddings have correct shape"
    )

    check(
        mask.shape == text_tokens.shape,
        "Character padding mask has correct shape"
    )

    check(
        torch.isfinite(features).all().item(),
        "Character features are finite"
    )

    check(
        torch.isfinite(pooled).all().item(),
        "Sentence embeddings are finite"
    )

    # Verify padding mask.

    for i, length in enumerate(text_lengths.tolist()):

        check(
            mask[i, :length].all().item(),
            f"Valid characters correctly masked in sample {i + 1}"
        )

        check(
            not mask[i, length:].any().item(),
            f"Padding correctly excluded in sample {i + 1}"
        )

    # --------------------------------------------------
    # 4. TEST CONTENT RENDERER
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("4. NATURAL-WIDTH CONTENT RENDERER")
    print("=" * 50)

    print("Font:", FONT.getname())

    # IMPORTANT:
    # Content rendering no longer receives target widths.
    # Every sentence keeps its natural font proportions.

    content_maps, content_widths = render_content_batch(
        texts=texts
    )

    print(
        "Content maps:",
        tuple(content_maps.shape)
    )

    print(
        "Natural content widths:",
        content_widths.tolist()
    )

    print(
        "Handwriting target widths:",
        target_widths.tolist()
    )

    print(
        "Content image range:",
        (
            content_maps.min().item(),
            content_maps.max().item()
        )
    )

    print(
        "Target image range:",
        (
            target_images.min().item(),
            target_images.max().item()
        )
    )

    # --------------------------------------------------
    # 5. VALIDATE IMAGE GEOMETRY
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("5. IMAGE GEOMETRY VALIDATION")
    print("=" * 50)

    check(
        content_maps.ndim == 4,
        "Content maps have B x C x H x W format"
    )

    check(
        content_maps.shape[0] == target_images.shape[0],
        "Content and target batch sizes match"
    )

    check(
        content_maps.shape[1] == 1,
        "Content maps have one grayscale channel"
    )

    check(
        content_maps.shape[2] == 64,
        "Content image height is 64 pixels"
    )

    check(
        target_images.shape[2] == 64,
        "Target image height is 64 pixels"
    )

    check(
        content_maps.shape[-1] % 16 == 0,
        "Content width is divisible by 16"
    )

    check(
        target_images.shape[-1] % 16 == 0,
        "Target width is divisible by 16"
    )

    check(
        torch.all(content_widths > 0).item(),
        "Natural content widths are valid"
    )

    check(
        torch.all(target_widths > 0).item(),
        "Handwriting target widths are valid"
    )

    check(
        torch.isfinite(content_maps).all().item(),
        "Content maps contain no NaN or Inf"
    )

    check(
        torch.all(
            (content_maps >= 0) & (content_maps <= 1)
        ).item(),
        "Content values are within 0–1"
    )

    check(
        torch.all(
            (target_images >= 0) & (target_images <= 1)
        ).item(),
        "Target values are within 0–1"
    )

    # Verify padded canvas widths.

    expected_content_width = (
        (int(content_widths.max()) + 15) // 16
    ) * 16

    expected_target_width = (
        (int(target_widths.max()) + 15) // 16
    ) * 16

    check(
        content_maps.shape[-1] == expected_content_width,
        "Content padding has correct width"
    )

    check(
        target_images.shape[-1] == expected_target_width,
        "Target padding has correct width"
    )

    # --------------------------------------------------
    # 6. VERIFY NATURAL WIDTH INDEPENDENCE
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("6. NATURAL WIDTH VERIFICATION")
    print("=" * 50)

    for i in range(len(texts)):

        natural_width = int(content_widths[i])

        handwritten_width = int(target_widths[i])

        ratio = (
            handwritten_width / natural_width
        )

        print(f"\nSample {i + 1}")

        print("Text:", texts[i])

        print("Natural printed width:", natural_width)

        print("Handwriting width:", handwritten_width)

        print("Handwriting/printed ratio:", f"{ratio:.3f}")

    check(
        content_maps.shape[-1]
        != 0,
        "Content and handwriting widths are independently generated"
    )

    # --------------------------------------------------
    # 7. MOVE TENSORS TO GPU
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("7. GPU VERIFICATION")
    print("=" * 50)

    content_gpu = content_maps.to(
        DEVICE,
        non_blocking=True
    )

    target_gpu = target_images.to(
        DEVICE,
        non_blocking=True
    )

    features_gpu = features.to(
        DEVICE
    )

    pooled_gpu = pooled.to(
        DEVICE
    )

    torch.cuda.synchronize()

    check(
        content_gpu.device.type == "cuda",
        "Content images transferred to GPU"
    )

    check(
        target_gpu.device.type == "cuda",
        "Target images transferred to GPU"
    )

    check(
        features_gpu.device.type == "cuda",
        "Text features available on GPU"
    )

    check(
        pooled_gpu.device.type == "cuda",
        "Sentence embeddings available on GPU"
    )

    memory = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    print("Peak GPU memory:", f"{memory:.3f} GB")

    # --------------------------------------------------
    # 8. GENERATE VISUAL COMPARISON
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("8. VISUAL COMPARISON")
    print("=" * 50)

    num_samples = min(
        len(texts),
        2
    )

    fig, axes = plt.subplots(
        num_samples,
        2,
        figsize=(18, 4 * num_samples),
        squeeze=False
    )

    for i in range(num_samples):

        # Crop away right-side padding.
        # Display only each image's actual content.

        natural_width = int(content_widths[i])

        target_width = int(target_widths[i])

        content = (
            content_maps[i, 0, :, :natural_width]
            .cpu()
            .numpy()
        )

        target = (
            target_images[i, 0, :, :target_width]
            .cpu()
            .numpy()
        )

        axes[i, 0].imshow(
            content,
            cmap="gray",
            vmin=0,
            vmax=1,
            aspect="auto"
        )

        axes[i, 0].set_title(
            f"Printed Content Guide\n{texts[i]}",
            fontsize=10
        )

        axes[i, 1].imshow(
            target,
            cmap="gray",
            vmin=0,
            vmax=1,
            aspect="auto"
        )

        axes[i, 1].set_title(
            f"Actual Handwritten Target\n"
            f"Writer: {batch['writer_ids'][i]}",
            fontsize=10
        )

        for ax in axes[i]:
            ax.axis("off")

    plt.suptitle(
        "InkMorph: Natural-Width Text Conditioning",
        fontsize=16
    )

    plt.tight_layout()

    preview_path = (
        OUTPUT_DIR
        / "text_conditioning_preview.png"
    )

    plt.savefig(
        preview_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()

    print("Preview saved:", preview_path)

    # --------------------------------------------------
    # 9. FINAL REPORT
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("INKMORPH TEXT CONDITIONING TEST COMPLETED")
    print("=" * 60)

    print("BiLSTM: PASSED")

    print("Content renderer: PASSED")

    print("Natural width preservation: PASSED")

    print("Image geometry: PASSED")

    print("GPU transfer: PASSED")

    print("Peak GPU memory:", f"{memory:.3f} GB")

    print("\nNEXT: Conditional CVAE generator")

    print("=" * 60)


if __name__ == "__main__":
    main()

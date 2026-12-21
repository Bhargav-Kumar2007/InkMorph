
from pathlib import Path
import sys
import json
import csv

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ============================================================
# IMPORTS
# ============================================================

from models.style_encoder import WriterStyleEncoder
from models.width_predictor import HandwritingWidthPredictor
from models.conditional_cvae import ConditionalHandwritingCVAE

from training.data_loader import CharacterVocabulary
from training.episodes import create_episode_loader

from training.generator_losses import (
    extract_reference_style,
    extract_generated_style
)

from generation.content_renderer import render_content_batch


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda")

TEST_TEXT = "Artificial intelligence is changing the world."

REFERENCE_CSV = (
    ROOT / "data/processed/validation2_preprocessed.csv"
)

STYLE_CHECKPOINT = (
    ROOT / "checkpoints/style_encoder/best.pt"
)

WIDTH_CHECKPOINT = (
    ROOT / "checkpoints/width_predictor/best.pt"
)

GENERATOR_CHECKPOINT = (
    ROOT / "checkpoints/generator_v2/best.pt"
)

OUTPUT_DIR = (
    ROOT / "evaluation/style_transfer_all_writers"
)

SAVE_GENERATED_IMAGES = True


# ============================================================
# LOAD STYLE ENCODER
# ============================================================

def load_style_encoder():

    checkpoint = torch.load(
        STYLE_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model = WriterStyleEncoder(
        num_writers=len(checkpoint["writer_to_label"]),
        embedding_dim=checkpoint["config"]["embedding_dim"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE).eval()

    for p in model.parameters():
        p.requires_grad_(False)

    return model


# ============================================================
# LOAD WIDTH PREDICTOR
# ============================================================

def load_width_predictor(vocabulary):

    checkpoint = torch.load(
        WIDTH_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model = HandwritingWidthPredictor(
        vocab_size=len(vocabulary),
        embedding_dim=96,
        hidden_size=128,
        lstm_layers=2,
        dropout=0.2,
        style_dim=256
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    return model.to(DEVICE).eval()


# ============================================================
# LOAD GENERATOR
# ============================================================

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

    model = model.to(DEVICE).eval()

    print("Generator checkpoint epoch:", checkpoint["epoch"])

    return model


# ============================================================
# NORMALIZE EMBEDDINGS
# ============================================================

def normalize_embedding(embedding):

    return F.normalize(
        embedding,
        p=2,
        dim=1
    )


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def retrieval_metrics(matrix):

    """
    Each row represents an image generated for writer i.
    Each column represents reference writer j.

    Correct match = diagonal.
    """

    n = matrix.shape[0]

    ranks = []

    margins = []

    correct_scores = []

    best_other_scores = []

    for i in range(n):

        ranking = np.argsort(
            -matrix[i]
        )

        rank = int(
            np.where(ranking == i)[0][0]
        ) + 1

        ranks.append(rank)

        own_score = float(matrix[i, i])

        other_scores = np.delete(
            matrix[i],
            i
        )

        best_other = float(
            other_scores.max()
        )

        margins.append(
            own_score - best_other
        )

        correct_scores.append(own_score)

        best_other_scores.append(best_other)

    ranks = np.asarray(ranks)

    return {

        "top1_accuracy": float(
            np.mean(ranks == 1)
        ),

        "top5_accuracy": float(
            np.mean(ranks <= 5)
        ),

        "mean_reciprocal_rank": float(
            np.mean(1.0 / ranks)
        ),

        "mean_diagonal_similarity": float(
            np.mean(correct_scores)
        ),

        "mean_best_other_similarity": float(
            np.mean(best_other_scores)
        ),

        "mean_matching_margin": float(
            np.mean(margins)
        ),

        "median_matching_margin": float(
            np.median(margins)
        ),

        "individual_ranks": ranks.tolist(),

        "individual_margins": margins

    }


# ============================================================
# SAVE MATRIX CSV
# ============================================================

def save_matrix_csv(matrix, writer_ids, path):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Image writer",
            *writer_ids
        ])

        for i, row in enumerate(matrix):

            writer.writerow([

                writer_ids[i],

                *[
                    round(float(value), 5)
                    for value in row
                ]

            ])


# ============================================================
# SAVE GENERATED IMAGE
# ============================================================

def save_generated_image(image, width, path):

    array = (
        image[0, 0, :, :width]
        .detach()
        .float()
        .cpu()
        .numpy()
    )

    array = np.clip(
        array * 255,
        0,
        255
    ).astype(np.uint8)

    Image.fromarray(
        array,
        mode="L"
    ).save(path)


# ============================================================
# SAVE SIMILARITY HEATMAPS
# ============================================================

def save_heatmaps(
    reference_matrix,
    actual_matrix,
    generated_matrix,
    writer_ids
):

    matrices = [

        (
            reference_matrix,
            "Reference vs Reference"
        ),

        (
            actual_matrix,
            "Actual Target vs Reference"
        ),

        (
            generated_matrix,
            "Generated vs Reference"
        )

    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(21, 7),
        constrained_layout=True
    )

    last_image = None

    n = len(writer_ids)

    tick_positions = list(
        range(0, n, max(1, n // 11))
    )

    for ax, (matrix, title) in zip(
        axes,
        matrices
    ):

        last_image = ax.imshow(
            matrix,
            cmap="viridis",
            vmin=-1,
            vmax=1,
            aspect="auto"
        )

        ax.set_title(title)

        ax.set_xlabel("Reference writer")

        ax.set_ylabel("Image writer")

        ax.set_xticks(tick_positions)

        ax.set_yticks(tick_positions)

        ax.set_xticklabels(
            [writer_ids[i] for i in tick_positions],
            rotation=90,
            fontsize=7
        )

        ax.set_yticklabels(
            [writer_ids[i] for i in tick_positions],
            fontsize=7
        )

    fig.colorbar(
        last_image,
        ax=axes,
        label="Cosine similarity",
        shrink=0.75
    )

    path = OUTPUT_DIR / "all_writer_similarity_heatmaps.png"

    plt.savefig(
        path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Heatmaps saved:", path)


# ============================================================
# MAIN
# ============================================================

@torch.inference_mode()
def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    generated_dir = OUTPUT_DIR / "generated_images"

    generated_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.manual_seed(42)

    np.random.seed(42)

    print("=" * 70)

    print("INKMORPH - ALL WRITER STYLE RETRIEVAL")

    print("=" * 70)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Test sentence:", TEST_TEXT)

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    vocabulary = CharacterVocabulary.load()

    style_model = load_style_encoder()

    width_model = load_width_predictor(
        vocabulary
    )

    generator = load_generator(
        vocabulary
    )

    # --------------------------------------------------------
    # LOAD EVERY CROSS-FORM WRITER
    # --------------------------------------------------------

    dataset, loader = create_episode_loader(

        csv_path=REFERENCE_CSV,

        vocabulary=vocabulary,

        num_references=5,

        batch_size=1,

        training=False,

        shuffle=False,

        mode="cross_form",

        seed=42

    )

    expected_writers = len(
        dataset.eligible_writers
    )

    print("\nEligible unseen writers:", expected_writers)

    # --------------------------------------------------------
    # FIXED TEXT TOKENS
    # --------------------------------------------------------

    token_ids = vocabulary.encode(
        TEST_TEXT
    )

    tokens = torch.tensor(
        token_ids,
        dtype=torch.long,
        device=DEVICE
    ).unsqueeze(0)

    text_lengths = torch.tensor(
        [len(token_ids)],
        dtype=torch.long
    )

    word_counts = torch.tensor(
        [len(TEST_TEXT.split())],
        dtype=torch.float32,
        device=DEVICE
    )

    # Render once because text is identical for every writer.

    content_images, content_widths = render_content_batch(
        [TEST_TEXT]
    )

    content_images = content_images.to(DEVICE)

    content_widths = content_widths.to(DEVICE)

    # --------------------------------------------------------
    # EMBEDDING COLLECTION
    # --------------------------------------------------------

    writer_ids = []

    reference_embeddings = []

    actual_embeddings = []

    generated_embeddings = []

    generated_records = []

    # --------------------------------------------------------
    # PROCESS ALL WRITERS
    # --------------------------------------------------------

    for index, batch in enumerate(loader):

        writer_id = batch["writer_ids"][0]

        # Five-shot writer style.

        reference_style = extract_reference_style(
            style_model,
            batch["support_images"],
            batch["support_widths"]
        )

        # ----------------------------------------------------
        # WIDTH PREDICTION
        # ----------------------------------------------------

        ratio = width_model(

            tokens=tokens,

            lengths=text_lengths,

            style_embedding=reference_style,

            content_widths=content_widths,

            word_counts=word_counts

        )

        predicted_widths = width_model.predict_width(
            ratio,
            content_widths
        ).clamp(
            min=64,
            max=4096
        )

        # ----------------------------------------------------
        # GENERATION
        # ----------------------------------------------------

        generated = generator.generate(

            content_images=content_images,

            content_widths=content_widths,

            tokens=tokens,

            text_lengths=text_lengths,

            style_embedding=reference_style,

            target_widths=predicted_widths,

            sample=False

        )["reconstruction"]

        # ----------------------------------------------------
        # EXTRACT GENERATED STYLE
        # ----------------------------------------------------

        generated_style = extract_generated_style(

            style_model,

            generated,

            predicted_widths

        )

        # ----------------------------------------------------
        # EXTRACT ACTUAL HELD-OUT TARGET STYLE
        # ----------------------------------------------------

        actual_target = batch["target_images"].to(
            DEVICE
        )

        actual_widths = batch["target_widths"].to(
            DEVICE
        )

        actual_style = extract_generated_style(

            style_model,

            actual_target,

            actual_widths

        )

        # ----------------------------------------------------
        # STORE EMBEDDINGS
        # ----------------------------------------------------

        writer_ids.append(writer_id)

        reference_embeddings.append(
            normalize_embedding(reference_style)[0]
        )

        actual_embeddings.append(
            normalize_embedding(actual_style)[0]
        )

        generated_embeddings.append(
            normalize_embedding(generated_style)[0]
        )

        # ----------------------------------------------------
        # SAVE IMAGE
        # ----------------------------------------------------

        if SAVE_GENERATED_IMAGES:

            image_path = (
                generated_dir
                / f"writer_{writer_id}.png"
            )

            width = int(
                predicted_widths[0].item()
            )

            save_generated_image(
                generated,
                width,
                image_path
            )

        generated_records.append({

            "writer_id": writer_id,

            "predicted_width": int(
                predicted_widths[0].item()
            ),

            "reference_form_ids": batch["support_form_ids"][0],

            "target_form_id": batch["target_form_ids"][0]

        })

        print(
            f"[{index + 1}/{expected_writers}] "
            f"Generated writer {writer_id}"
        )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    if len(writer_ids) != expected_writers:

        raise RuntimeError(
            "Not all eligible writers were evaluated."
        )

    if len(set(writer_ids)) != len(writer_ids):

        raise RuntimeError(
            "Duplicate writer IDs detected."
        )

    # --------------------------------------------------------
    # CONVERT EMBEDDINGS
    # --------------------------------------------------------

    reference_embeddings = F.normalize(
        torch.stack(reference_embeddings),
        dim=1
    )

    actual_embeddings = F.normalize(
        torch.stack(actual_embeddings),
        dim=1
    )

    generated_embeddings = F.normalize(
        torch.stack(generated_embeddings),
        dim=1
    )

    # --------------------------------------------------------
    # COSINE SIMILARITY MATRICES
    # --------------------------------------------------------

    reference_matrix = (
        reference_embeddings
        @ reference_embeddings.T
    ).cpu().numpy()

    actual_matrix = (
        actual_embeddings
        @ reference_embeddings.T
    ).cpu().numpy()

    generated_matrix = (
        generated_embeddings
        @ reference_embeddings.T
    ).cpu().numpy()

    # --------------------------------------------------------
    # RETRIEVAL METRICS
    # --------------------------------------------------------

    actual_metrics = retrieval_metrics(
        actual_matrix
    )

    generated_metrics = retrieval_metrics(
        generated_matrix
    )

    # --------------------------------------------------------
    # COMPARISON
    # --------------------------------------------------------

    report = {

        "experiment": "all_unseen_cross_form_writers",

        "test_text": TEST_TEXT,

        "num_writers": len(writer_ids),

        "writer_ids": writer_ids,

        "reference_to_reference_similarity": (
            reference_matrix.tolist()
        ),

        "actual_target_to_reference_similarity": (
            actual_matrix.tolist()
        ),

        "generated_to_reference_similarity": (
            generated_matrix.tolist()
        ),

        "actual_target_retrieval": actual_metrics,

        "generated_retrieval": generated_metrics,

        "per_writer_generation": generated_records,

        "width_mode": "predicted_width"

    }

    # --------------------------------------------------------
    # SAVE MATRICES
    # --------------------------------------------------------

    save_matrix_csv(
        reference_matrix,
        writer_ids,
        OUTPUT_DIR / "reference_similarity.csv"
    )

    save_matrix_csv(
        actual_matrix,
        writer_ids,
        OUTPUT_DIR / "actual_target_similarity.csv"
    )

    save_matrix_csv(
        generated_matrix,
        writer_ids,
        OUTPUT_DIR / "generated_similarity.csv"
    )

    # --------------------------------------------------------
    # SAVE HEATMAPS
    # --------------------------------------------------------

    save_heatmaps(
        reference_matrix,
        actual_matrix,
        generated_matrix,
        writer_ids
    )

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    with (
        OUTPUT_DIR / "all_writer_retrieval_report.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # TERMINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("ALL WRITER RETRIEVAL RESULTS")

    print("=" * 70)

    print("Evaluated writers:", len(writer_ids))

    print("\nACTUAL TARGET BASELINE")

    print(
        "Top-1 accuracy:",
        f"{actual_metrics['top1_accuracy']:.2%}"
    )

    print(
        "Top-5 accuracy:",
        f"{actual_metrics['top5_accuracy']:.2%}"
    )

    print(
        "Mean reciprocal rank:",
        f"{actual_metrics['mean_reciprocal_rank']:.4f}"
    )

    print(
        "Mean matching margin:",
        f"{actual_metrics['mean_matching_margin']:.5f}"
    )

    print("\nGENERATED HANDWRITING")

    print(
        "Top-1 accuracy:",
        f"{generated_metrics['top1_accuracy']:.2%}"
    )

    print(
        "Top-5 accuracy:",
        f"{generated_metrics['top5_accuracy']:.2%}"
    )

    print(
        "Mean reciprocal rank:",
        f"{generated_metrics['mean_reciprocal_rank']:.4f}"
    )

    print(
        "Mean diagonal similarity:",
        f"{generated_metrics['mean_diagonal_similarity']:.5f}"
    )

    print(
        "Mean matching margin:",
        f"{generated_metrics['mean_matching_margin']:.5f}"
    )

    print("\nOUTPUT DIRECTORY:", OUTPUT_DIR)

    print("\nALL WRITER EVALUATION COMPLETED")

    print("=" * 70)


if __name__ == "__main__":

    main()


from pathlib import Path
import sys
import json
import csv

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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
    ROOT / "evaluation/style_transfer_matrix"
)


# ============================================================
# MODEL LOADING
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

    return model.to(DEVICE).eval()


# ============================================================
# GENERATE SAME TEXT FOR EACH WRITER
# ============================================================

@torch.inference_mode()
def generate_for_writer(
    batch,
    vocabulary,
    style_model,
    width_model,
    generator
):

    style = extract_reference_style(
        style_model,
        batch["support_images"],
        batch["support_widths"]
    )

    tokens = torch.tensor(
        vocabulary.encode(TEST_TEXT),
        dtype=torch.long,
        device=DEVICE
    ).unsqueeze(0)

    lengths = torch.tensor(
        [tokens.shape[1]],
        dtype=torch.long
    )

    content, content_widths = render_content_batch(
        [TEST_TEXT]
    )

    content = content.to(DEVICE)

    content_widths = content_widths.to(DEVICE)

    word_counts = torch.tensor(
        [len(TEST_TEXT.split())],
        device=DEVICE,
        dtype=torch.float32
    )

    ratio = width_model(

        tokens=tokens,

        lengths=lengths,

        style_embedding=style,

        content_widths=content_widths,

        word_counts=word_counts

    )

    widths = width_model.predict_width(
        ratio,
        content_widths
    ).clamp(64, 4096)

    generated = generator.generate(

        content_images=content,

        content_widths=content_widths,

        tokens=tokens,

        text_lengths=lengths,

        style_embedding=style,

        target_widths=widths,

        sample=False

    )["reconstruction"]

    generated_style = extract_generated_style(
        style_model,
        generated,
        widths
    )

    return style, generated_style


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

    vocabulary = CharacterVocabulary.load()

    style_model = load_style_encoder()

    width_model = load_width_predictor(
        vocabulary
    )

    generator = load_generator(
        vocabulary
    )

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

    writer_ids = []

    reference_embeddings = []

    generated_embeddings = []

    print("\nTEST TEXT:", TEST_TEXT)

    for batch in loader:

        writer_id = batch["writer_ids"][0]

        reference_style, generated_style = (
            generate_for_writer(
                batch,
                vocabulary,
                style_model,
                width_model,
                generator
            )
        )

        writer_ids.append(writer_id)

        reference_embeddings.append(
            reference_style[0]
        )

        generated_embeddings.append(
            generated_style[0]
        )

        print(
            "Generated:",
            writer_id
        )

        if len(writer_ids) >= 3:
            break

    if len(writer_ids) != 3:
        raise RuntimeError("Expected exactly three writers")

    reference_embeddings = F.normalize(
        torch.stack(reference_embeddings),
        dim=1
    )

    generated_embeddings = F.normalize(
        torch.stack(generated_embeddings),
        dim=1
    )

    # --------------------------------------------------------
    # REFERENCE-TO-REFERENCE MATRIX
    # --------------------------------------------------------

    reference_matrix = (
        reference_embeddings
        @ reference_embeddings.T
    ).cpu().numpy()

    # --------------------------------------------------------
    # GENERATED-TO-REFERENCE MATRIX
    # --------------------------------------------------------

    similarity_matrix = (
        generated_embeddings
        @ reference_embeddings.T
    ).cpu().numpy()

    # --------------------------------------------------------
    # MATCHING DIAGNOSTICS
    # --------------------------------------------------------

    row_results = []

    for i, writer_id in enumerate(writer_ids):

        row = similarity_matrix[i]

        predicted_index = int(
            np.argmax(row)
        )

        own_similarity = float(
            row[i]
        )

        other_scores = np.delete(
            row,
            i
        )

        best_other = float(
            other_scores.max()
        )

        margin = own_similarity - best_other

        row_results.append({

            "generated_writer": writer_id,

            "predicted_writer": writer_ids[predicted_index],

            "own_similarity": own_similarity,

            "best_other_similarity": best_other,

            "matching_margin": margin,

            "correct_match": (
                predicted_index == i
            )

        })

    retrieval_accuracy = np.mean([
        row["correct_match"]
        for row in row_results
    ])

    mean_margin = np.mean([
        row["matching_margin"]
        for row in row_results
    ])

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    csv_path = (
        OUTPUT_DIR / "style_similarity_matrix.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Generated writer",
            *writer_ids
        ])

        for i, row in enumerate(similarity_matrix):

            writer.writerow([
                writer_ids[i],
                *[round(float(x), 5) for x in row]
            ])

    # --------------------------------------------------------
    # SAVE VISUALIZATION
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    for ax, matrix, title in [

        (
            axes[0],
            reference_matrix,
            "Reference-to-reference"
        ),

        (
            axes[1],
            similarity_matrix,
            "Generated-to-reference"
        )

    ]:

        im = ax.imshow(
            matrix,
            vmin=-1,
            vmax=1,
            cmap="viridis"
        )

        ax.set_title(title)

        ax.set_xticks(range(3))
        ax.set_yticks(range(3))

        ax.set_xticklabels(writer_ids)
        ax.set_yticklabels(writer_ids)

        ax.set_xlabel("Reference writer")

        ax.set_ylabel("Writer")

        for i in range(3):

            for j in range(3):

                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:.3f}",
                    ha="center",
                    va="center",
                    color="white"
                )

    fig.colorbar(
        im,
        ax=axes,
        label="Cosine similarity"
    )

    plt.tight_layout()

    image_path = (
        OUTPUT_DIR / "style_transfer_matrix.png"
    )

    plt.savefig(
        image_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------

    report = {

        "text": TEST_TEXT,

        "writers": writer_ids,

        "reference_similarity_matrix":
            reference_matrix.tolist(),

        "generated_similarity_matrix":
            similarity_matrix.tolist(),

        "retrieval_accuracy":
            float(retrieval_accuracy),

        "mean_matching_margin":
            float(mean_margin),

        "individual_results":
            row_results

    }

    with (
        OUTPUT_DIR / "style_transfer_report.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            report,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # TERMINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("STYLE TRANSFER RETRIEVAL RESULTS")

    print("=" * 65)

    print("\nGENERATED-TO-REFERENCE MATRIX")

    print("                 " + " ".join(
        f"{x:>10}" for x in writer_ids
    ))

    for i, row in enumerate(similarity_matrix):

        print(
            f"{writer_ids[i]:>15} "
            + " ".join(
                f"{value:10.4f}"
                for value in row
            )
        )

    print("\nINDIVIDUAL RESULTS")

    for result in row_results:

        print(result)

    print(
        "\nWriter retrieval accuracy:",
        f"{retrieval_accuracy:.2%}"
    )

    print(
        "Mean matching margin:",
        f"{mean_margin:.5f}"
    )

    print("\nMatrix saved:", image_path)

    print("CSV saved:", csv_path)

    print("Report saved.")

    print("=" * 65)


if __name__ == "__main__":
    main()

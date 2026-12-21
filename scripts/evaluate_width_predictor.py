
from pathlib import Path
import sys
import csv

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.style_encoder import WriterStyleEncoder
from models.width_predictor import HandwritingWidthPredictor

from training.data_loader import CharacterVocabulary
from training.episodes import create_episode_loader

from generation.content_renderer import render_text_line


# ==================================================
# PATHS
# ==================================================

STYLE_CHECKPOINT = ROOT / "checkpoints/style_encoder/best.pt"

WIDTH_CHECKPOINT = ROOT / "checkpoints/width_predictor/best.pt"

VALIDATION_CSV = ROOT / "data/processed/validation2_preprocessed.csv"

OUTPUT_DIR = ROOT / "evaluation"

DEVICE = torch.device("cuda")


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

    return model


# ==================================================
# LOAD WIDTH PREDICTOR
# ==================================================

def load_width_predictor(vocab_size):

    checkpoint = torch.load(
        WIDTH_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model = HandwritingWidthPredictor(
        vocab_size=vocab_size,
        embedding_dim=96,
        hidden_size=128,
        lstm_layers=2,
        dropout=0.2,
        style_dim=256
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    print("Width checkpoint epoch:", checkpoint["epoch"])

    print(
        "Best validation MAPE:",
        checkpoint["best_validation_mape"]
    )

    return model


# ==================================================
# STYLE EMBEDDING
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
    ).to(DEVICE)

    widths = widths.reshape(-1).to(DEVICE)

    embeddings = style_model.encode(
        support,
        widths
    )

    embeddings = embeddings.reshape(
        B,
        K,
        -1
    )

    # Same mean-pooling procedure used in training.

    style_embedding = embeddings.mean(dim=1)

    style_embedding = torch.nn.functional.normalize(
        style_embedding,
        p=2,
        dim=1
    )

    return style_embedding


# ==================================================
# EVALUATION
# ==================================================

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
        len(vocabulary)
    )

    dataset, loader = create_episode_loader(
        csv_path=VALIDATION_CSV,
        vocabulary=vocabulary,
        num_references=5,
        batch_size=4,
        training=False,
        shuffle=False,
        mode="cross_form"
    )

    all_predictions = []
    all_targets = []
    all_baselines = []

    results = []

    for batch in loader:

        tokens = batch["text_tokens"].to(
            DEVICE,
            non_blocking=True
        )

        lengths = batch["text_lengths"]

        target_widths = batch["target_widths"].to(
            DEVICE
        ).float()

        style_embedding = extract_style(
            style_model,
            batch
        )

        # Natural font widths.

        content_widths = torch.tensor(
            [
                render_text_line(text)[1]
                for text in batch["texts"]
            ],
            device=DEVICE,
            dtype=torch.float32
        )

        word_counts = torch.tensor(
            [
                len(text.split())
                for text in batch["texts"]
            ],
            device=DEVICE,
            dtype=torch.float32
        )

        # Predict log width ratio.

        predicted_ratio = width_model(
            tokens=tokens,
            lengths=lengths,
            style_embedding=style_embedding,
            content_widths=content_widths,
            word_counts=word_counts
        )

        # Same output calculation used during training.

        predicted_widths = (
            content_widths
            * torch.exp(
                predicted_ratio.clamp(-2.0, 2.0)
            )
        )

        predictions = predicted_widths.cpu().numpy()

        targets = target_widths.cpu().numpy()

        baselines = content_widths.cpu().numpy()

        all_predictions.extend(predictions.tolist())
        all_targets.extend(targets.tolist())
        all_baselines.extend(baselines.tolist())

        for i in range(len(predictions)):

            results.append({

                "writer_id": batch["writer_ids"][i],

                "target_line_id": batch["target_line_ids"][i],

                "target_form_id": batch["target_form_ids"][i],

                "transcription": batch["texts"][i],

                "predicted_width": round(float(predictions[i]), 2),

                "actual_width": round(float(targets[i]), 2),

                "natural_font_width": round(float(baselines[i]), 2),

                "absolute_error": round(
                    abs(float(predictions[i] - targets[i])),
                    2
                ),

                "absolute_percentage_error": round(
                    abs(float(predictions[i] - targets[i]))
                    / max(float(targets[i]), 1)
                    * 100,
                    2
                )

            })

    # --------------------------------------------------
    # GLOBAL METRICS
    # --------------------------------------------------

    predictions = np.asarray(all_predictions)
    targets = np.asarray(all_targets)
    baselines = np.asarray(all_baselines)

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

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    output_csv = (
        OUTPUT_DIR
        / "width_predictor_validation2.csv"
    )

    with output_csv.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------
    # PRINT REPORT
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("INKMORPH WIDTH PREDICTOR - VALIDATION 2")
    print("=" * 60)

    print("Eligible writers:", len(dataset.eligible_writers))

    print("Evaluated episodes:", len(results))

    print("\nLEARNED MODEL")

    print(f"MAE: {mae:.2f} pixels")

    print(f"MAPE: {mape:.2f}%")

    print("\nNATURAL FONT BASELINE")

    print(f"MAE: {baseline_mae:.2f} pixels")

    print(f"MAPE: {baseline_mape:.2f}%")

    if baseline_mape > 0:

        improvement = (
            (baseline_mape - mape)
            / baseline_mape
        ) * 100

        print(f"\nRelative MAPE improvement: {improvement:.2f}%")

    print("\nFIRST 10 PREDICTIONS")

    for row in results[:10]:

        print(
            row["writer_id"],
            "|",
            row["transcription"][:45],
            "| Predicted:",
            row["predicted_width"],
            "| Actual:",
            row["actual_width"]
        )

    print("\nResults saved:", output_csv)

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()

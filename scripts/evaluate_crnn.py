
from pathlib import Path
import sys
import csv
import json

import torch

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from models.crnn import CRNN

from training.data_loader import (
    CharacterVocabulary,
    create_dataloader
)

from training.metrics import (
    greedy_decode,
    calculate_cer,
    edit_distance
)


CHECKPOINT = ROOT / "checkpoints/crnn/best.pt"

CSV_PATH = ROOT / "data/processed/validation2_preprocessed.csv"

OUTPUT_DIR = ROOT / "evaluation"

BATCH_SIZE = 8


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    device = torch.device("cuda")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------
    # LOAD CHECKPOINT
    # ----------------------------------------

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    vocabulary = CharacterVocabulary.load()

    model = CRNN(
        num_classes=len(vocabulary),
        hidden_size=config["hidden_size"],
        lstm_layers=config["lstm_layers"],
        dropout=config["dropout"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Best validation CER:", checkpoint["best_validation_cer"])
    print("GPU:", torch.cuda.get_device_name(0))

    # ----------------------------------------
    # VALIDATION 2 DATA
    # ----------------------------------------

    dataset, loader = create_dataloader(
        CSV_PATH,
        vocabulary,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    references = []
    predictions = []

    results = []

    total_word_errors = 0
    total_reference_words = 0

    # ----------------------------------------
    # INFERENCE
    # ----------------------------------------

    with torch.inference_mode():

        for batch in loader:

            images = batch["images"].to(
                device,
                non_blocking=True
            )

            log_probs = model(images)

            batch_predictions = greedy_decode(
                log_probs,
                batch["input_lengths"],
                vocabulary
            )

            for i, prediction in enumerate(batch_predictions):

                reference = batch["texts"][i]

                line_id = batch["line_ids"][i]

                writer_id = batch["writer_ids"][i]

                char_errors = edit_distance(
                    reference,
                    prediction
                )

                reference_length = len(reference)

                line_cer = (
                    char_errors / reference_length
                    if reference_length else 0.0
                )

                ref_words = reference.split()

                pred_words = prediction.split()

                word_errors = edit_distance(
                    ref_words,
                    pred_words
                )

                total_word_errors += word_errors

                total_reference_words += len(ref_words)

                references.append(reference)

                predictions.append(prediction)

                results.append({

                    "line_id": line_id,

                    "writer_id": writer_id,

                    "reference": reference,

                    "prediction": prediction,

                    "character_errors": char_errors,

                    "character_count": reference_length,

                    "line_cer": line_cer,

                    "word_errors": word_errors

                })

    # ----------------------------------------
    # GLOBAL METRICS
    # ----------------------------------------

    cer = calculate_cer(
        references,
        predictions
    )

    wer = (
        total_word_errors / total_reference_words
        if total_reference_words else 0.0
    )

    # ----------------------------------------
    # SAVE PREDICTIONS
    # ----------------------------------------

    output_csv = (
        OUTPUT_DIR
        / "crnn_validation2_predictions.csv"
    )

    with output_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()

        writer.writerows(results)

    # ----------------------------------------
    # SAVE SUMMARY
    # ----------------------------------------

    summary = {

        "checkpoint_epoch": checkpoint["epoch"],

        "checkpoint_validation1_cer":
            checkpoint["best_validation_cer"],

        "validation2_samples": len(results),

        "validation2_cer": cer,

        "validation2_wer": wer,

        "gpu": torch.cuda.get_device_name(0)

    }

    output_json = (
        OUTPUT_DIR
        / "crnn_validation2_summary.json"
    )

    with output_json.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # ----------------------------------------
    # DISPLAY RESULTS
    # ----------------------------------------

    print("\n" + "=" * 55)
    print("VALIDATION 2 RESULTS")
    print("=" * 55)

    print("Samples:", len(results))

    print(f"CER: {cer:.4%}")

    print(f"WER: {wer:.4%}")

    print(f"Character error proxy: {(1-cer)*100:.2f}%")

    print("\nWORST 10 RECOGNITION EXAMPLES")

    worst = sorted(
        results,
        key=lambda r: r["line_cer"],
        reverse=True
    )

    for row in worst[:10]:

        print("\nLINE:", row["line_id"])

        print("WRITER:", row["writer_id"])

        print("TRUE:", row["reference"])

        print("PRED:", row["prediction"])

        print("CER:", f"{row['line_cer']:.2%}")

    print("\nSaved predictions:", output_csv)

    print("Saved summary:", output_json)

    print("\nEVALUATION COMPLETED")


if __name__ == "__main__":
    main()

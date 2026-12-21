
from pathlib import Path
import sys
import csv

import cv2
import torch
import numpy as np

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.crnn import CRNN
from training.data_loader import CharacterVocabulary
from training.metrics import greedy_decode


# ============================================================
# CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda")

INPUT_DIR = ROOT / "outputs/custom_generation"

OUTPUT_DIR = ROOT / "evaluation/fixed_thresholds"

CRNN_CHECKPOINT = ROOT / "checkpoints/crnn/best.pt"

THRESHOLDS = [160, 180, 200, 220, 240]

IMAGE_NAMES = [
    "prior_mean.png",
    "sample_1.png",
    "sample_2.png",
    "sample_3.png"
]


# ============================================================
# LOAD CRNN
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

    model = model.to(DEVICE).eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model


# ============================================================
# IMAGE FILTERS
# ============================================================

def gamma_filter(image, gamma=1.6):

    normalized = image.astype(
        np.float32
    ) / 255.0

    corrected = np.power(
        normalized,
        gamma
    )

    return np.clip(
        corrected * 255,
        0,
        255
    ).astype(np.uint8)


def fixed_threshold(image, threshold):

    _, result = cv2.threshold(
        image,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    return result


def create_variants(image):

    variants = {
        "original": image.copy(),

        "gamma_1.6": gamma_filter(
            image,
            gamma=1.6
        )
    }

    for threshold in THRESHOLDS:

        variants[f"threshold_{threshold}"] = (
            fixed_threshold(
                image,
                threshold
            )
        )

    return variants


# ============================================================
# OCR
# ============================================================

@torch.inference_mode()
def recognize(model, image, vocabulary):

    height, width = image.shape

    if height != 64:

        raise ValueError(
            f"Expected height 64, received {height}"
        )

    if width % 4 != 0:

        raise ValueError(
            f"Width must be divisible by 4. Received {width}"
        )

    tensor = torch.from_numpy(
        image.astype(np.float32) / 255.0
    )

    tensor = tensor.unsqueeze(0).unsqueeze(0)

    tensor = tensor.to(DEVICE)

    log_probs = model(tensor)

    input_lengths = torch.tensor(
        [width // 4],
        dtype=torch.long
    )

    prediction = greedy_decode(
        log_probs,
        input_lengths,
        vocabulary
    )

    return prediction[0]


# ============================================================
# IMAGE METRICS
# ============================================================

def calculate_metrics(image):

    return {

        "mean_intensity": round(
            float(image.mean()),
            2
        ),

        "ink_ratio_220": round(
            float(np.mean(image < 220)),
            4
        ),

        "ink_ratio_245": round(
            float(np.mean(image < 245)),
            4
        ),

        "black_pixel_ratio": round(
            float(np.mean(image == 0)),
            4
        )

    }


# ============================================================
# CONTACT SHEET
# ============================================================

def create_contact_sheet(all_results):

    variant_names = [
        "original",
        "gamma_1.6"
    ] + [
        f"threshold_{t}"
        for t in THRESHOLDS
    ]

    cell_width = 750
    cell_height = 100
    label_width = 145

    margin = 15

    columns = len(variant_names)

    rows = len(all_results)

    sheet = Image.new(
        "RGB",
        (
            margin * 2 + label_width + columns * cell_width,
            margin * 2 + rows * cell_height
        ),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    font = ImageFont.load_default()

    # Headings.

    for j, name in enumerate(variant_names):

        x = (
            margin
            + label_width
            + j * cell_width
            + 10
        )

        draw.text(
            (x, 3),
            name,
            fill="black",
            font=font
        )

    # Image rows.

    for i, (filename, variants) in enumerate(
        all_results.items()
    ):

        y = margin + i * cell_height

        draw.text(
            (margin, y + 35),
            filename,
            fill="black",
            font=font
        )

        for j, variant_name in enumerate(
            variant_names
        ):

            image = Image.fromarray(
                variants[variant_name]
            )

            image.thumbnail(
                (
                    cell_width - 20,
                    cell_height - 20
                ),
                Image.Resampling.LANCZOS
            )

            x = (
                margin
                + label_width
                + j * cell_width
                + 10
            )

            image_y = y + (
                cell_height - image.height
            ) // 2

            sheet.paste(
                image.convert("RGB"),
                (x, image_y)
            )

    output_path = (
        OUTPUT_DIR / "threshold_comparison.png"
    )

    sheet.save(output_path)

    print("\nCONTACT SHEET:", output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    vocabulary = CharacterVocabulary.load()

    recognizer = load_recognizer(vocabulary)

    all_results = {}

    metric_rows = []

    print("=" * 65)

    print("INKMORPH FIXED THRESHOLD EXPERIMENT")

    print("=" * 65)

    for filename in IMAGE_NAMES:

        image_path = INPUT_DIR / filename

        if not image_path.exists():

            print("\n[SKIPPED] Missing:", filename)

            continue

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            raise RuntimeError(
                f"Unable to read {filename}"
            )

        if image.shape[0] != 64 or image.shape[1] % 4 != 0:

            raise ValueError(
                f"Unexpected dimensions for {filename}: {image.shape}"
            )

        print("\n" + "=" * 55)

        print("IMAGE:", filename)

        print("Dimensions:", image.shape)

        print("=" * 55)

        variants = create_variants(image)

        all_results[filename] = variants

        for name, processed in variants.items():

            # Save processed image.

            output_path = (
                OUTPUT_DIR
                / f"{Path(filename).stem}_{name}.png"
            )

            cv2.imwrite(
                str(output_path),
                processed
            )

            # Run CRNN.

            prediction = recognize(
                recognizer,
                processed,
                vocabulary
            )

            metrics = calculate_metrics(
                processed
            )

            metric_rows.append({

                "image": filename,

                "variant": name,

                "crnn_prediction": prediction,

                **metrics

            })

            print(f"\n{name.upper()}")

            print("OCR:", prediction)

            print("Mean intensity:", metrics["mean_intensity"])

            print("Ink ratio:", metrics["ink_ratio_220"])

    if not all_results:

        raise RuntimeError(
            "No generated images found."
        )

    # --------------------------------------------------------
    # CONTACT SHEET
    # --------------------------------------------------------

    create_contact_sheet(
        all_results
    )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    csv_path = (
        OUTPUT_DIR
        / "threshold_metrics.csv"
    )

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=metric_rows[0].keys()
        )

        writer.writeheader()

        writer.writerows(metric_rows)

    print("\n" + "=" * 65)

    print("THRESHOLD EXPERIMENT COMPLETED")

    print("Contact sheet:", OUTPUT_DIR / "threshold_comparison.png")

    print("Metrics:", csv_path)

    print("=" * 65)


if __name__ == "__main__":

    main()

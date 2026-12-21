
from pathlib import Path
import sys
import csv

import cv2
import torch
import numpy as np

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.crnn import CRNN
from training.data_loader import CharacterVocabulary
from training.metrics import greedy_decode


# ==================================================
# CONFIGURATION
# ==================================================

DEVICE = torch.device("cuda")

INPUT_DIR = ROOT / "outputs/custom_generation"

OUTPUT_DIR = ROOT / "evaluation/mild_sharpening"

CRNN_CHECKPOINT = ROOT / "checkpoints/crnn/best.pt"

IMAGE_NAMES = [
    "prior_mean.png",
    "sample_1.png",
    "sample_2.png"
]

SHARPENING_AMOUNTS = [
    0.10,
    0.20,
    0.30
]

SIGMAS = [
    0.7,
    1.0
]


# ==================================================
# LOAD CRNN
# ==================================================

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


# ==================================================
# UNSHARP MASKING
# ==================================================

def sharpen(image, amount, sigma):

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    result = cv2.addWeighted(
        image,
        1.0 + amount,
        blurred,
        -amount,
        0
    )

    return np.clip(
        result,
        0,
        255
    ).astype(np.uint8)


# ==================================================
# OCR
# ==================================================

@torch.inference_mode()
def recognize(model, image, vocabulary):

    height, width = image.shape

    tensor = torch.from_numpy(
        image.astype(np.float32) / 255.0
    )

    tensor = tensor.unsqueeze(0).unsqueeze(0)

    tensor = tensor.to(DEVICE)

    log_probs = model(tensor)

    lengths = torch.tensor(
        [width // 4],
        dtype=torch.long
    )

    return greedy_decode(
        log_probs,
        lengths,
        vocabulary
    )[0]


# ==================================================
# IMAGE METRICS
# ==================================================

def get_metrics(image):

    laplacian = cv2.Laplacian(
        image,
        cv2.CV_64F
    )

    return {

        "mean_intensity": round(
            float(image.mean()), 2
        ),

        "ink_ratio": round(
            float(np.mean(image < 220)), 4
        ),

        "edge_variance": round(
            float(laplacian.var()), 2
        )

    }


# ==================================================
# CONTACT SHEET
# ==================================================

def create_contact_sheet(results):

    columns = [
        "original"
    ]

    columns += [
        f"a{amount:.2f}_s{sigma:.1f}"
        for sigma in SIGMAS
        for amount in SHARPENING_AMOUNTS
    ]

    cell_width = 650
    cell_height = 120
    label_width = 130
    margin = 15

    sheet = Image.new(
        "RGB",
        (
            margin * 2
            + label_width
            + len(columns) * cell_width,
            margin * 2
            + len(results) * cell_height
        ),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for j, name in enumerate(columns):

        x = (
            margin
            + label_width
            + j * cell_width
            + 5
        )

        draw.text(
            (x, 4),
            name,
            fill="black"
        )

    for i, (filename, variants) in enumerate(
        results.items()
    ):

        y = margin + i * cell_height

        draw.text(
            (margin, y + 40),
            filename,
            fill="black"
        )

        for j, name in enumerate(columns):

            image = Image.fromarray(
                variants[name]
            )

            image.thumbnail(
                (cell_width - 15, cell_height - 20),
                Image.Resampling.LANCZOS
            )

            x = (
                margin
                + label_width
                + j * cell_width
                + 5
            )

            image_y = y + (
                cell_height - image.height
            ) // 2

            sheet.paste(
                image.convert("RGB"),
                (x, image_y)
            )

    output = OUTPUT_DIR / "mild_sharpening_comparison.png"

    sheet.save(output)

    print("\nComparison saved:", output)


# ==================================================
# MAIN
# ==================================================

def main():

    if not torch.cuda.is_available():

        raise RuntimeError("CUDA unavailable")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    vocabulary = CharacterVocabulary.load()

    recognizer = load_recognizer(vocabulary)

    results = {}

    records = []

    print("=" * 65)
    print("INKMORPH MILD SHARPENING EXPERIMENT")
    print("=" * 65)

    for filename in IMAGE_NAMES:

        path = INPUT_DIR / filename

        if not path.exists():

            print("[SKIP]", filename)
            continue

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        variants = {
            "original": image.copy()
        }

        for sigma in SIGMAS:

            for amount in SHARPENING_AMOUNTS:

                name = f"a{amount:.2f}_s{sigma:.1f}"

                variants[name] = sharpen(
                    image,
                    amount,
                    sigma
                )

        results[filename] = variants

        print("\nIMAGE:", filename)

        for name, processed in variants.items():

            prediction = recognize(
                recognizer,
                processed,
                vocabulary
            )

            metrics = get_metrics(processed)

            cv2.imwrite(
                str(OUTPUT_DIR / f"{Path(filename).stem}_{name}.png"),
                processed
            )

            records.append({

                "image": filename,

                "variant": name,

                "ocr": prediction,

                **metrics

            })

            print(f"\n{name}")

            print("OCR:", prediction)

            print("Metrics:", metrics)

    if not results:

        raise RuntimeError("No input images found")

    create_contact_sheet(results)

    with (
        OUTPUT_DIR / "sharpening_metrics.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)

    print("\n" + "=" * 65)

    print("MILD SHARPENING TEST COMPLETED")

    print("Output:", OUTPUT_DIR)

    print("=" * 65)


if __name__ == "__main__":
    main()

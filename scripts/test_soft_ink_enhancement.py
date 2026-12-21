
from pathlib import Path
import sys
import csv

import cv2
import numpy as np
import torch

from PIL import Image, ImageDraw, ImageFont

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

OUTPUT_DIR = ROOT / "evaluation/soft_ink_enhancement"

CRNN_CHECKPOINT = ROOT / "checkpoints/crnn/best.pt"

IMAGE_NAMES = [
    "prior_mean.png",
    "sample_1.png",
    "sample_2.png",
    "sample_3.png"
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

    for p in model.parameters():
        p.requires_grad_(False)

    return model


# ==================================================
# GAMMA CORRECTION
# ==================================================

def gamma_correction(image, gamma):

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


# ==================================================
# UNSHARP MASKING
# ==================================================

def unsharp_mask(
    image,
    amount=0.5,
    sigma=1.0
):

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    sharpened = cv2.addWeighted(
        image,
        1.0 + amount,
        blurred,
        -amount,
        0
    )

    return np.clip(
        sharpened,
        0,
        255
    ).astype(np.uint8)


# ==================================================
# CREATE IMAGE VARIANTS
# ==================================================

def create_variants(image):

    gamma_075 = gamma_correction(
        image,
        0.75
    )

    gamma_085 = gamma_correction(
        image,
        0.85
    )

    sharpened = unsharp_mask(
        image,
        amount=0.5,
        sigma=1.0
    )

    combined_075 = unsharp_mask(
        gamma_075,
        amount=0.5,
        sigma=1.0
    )

    combined_085 = unsharp_mask(
        gamma_085,
        amount=0.5,
        sigma=1.0
    )

    return {

        "original": image,

        "gamma_075": gamma_075,

        "gamma_085": gamma_085,

        "unsharp": sharpened,

        "combined_075": combined_075,

        "combined_085": combined_085

    }


# ==================================================
# OCR
# ==================================================

@torch.inference_mode()
def recognize(model, image, vocabulary):

    height, width = image.shape

    if height != 64 or width % 4 != 0:

        raise ValueError(
            f"Invalid image dimensions: {image.shape}"
        )

    tensor = torch.from_numpy(
        image.astype(np.float32) / 255.0
    ).unsqueeze(0).unsqueeze(0)

    tensor = tensor.to(DEVICE)

    log_probs = model(tensor)

    lengths = torch.tensor(
        [width // 4],
        dtype=torch.long
    )

    prediction = greedy_decode(
        log_probs,
        lengths,
        vocabulary
    )

    return prediction[0]


# ==================================================
# IMAGE STATISTICS
# ==================================================

def image_statistics(image):

    laplacian = cv2.Laplacian(
        image,
        cv2.CV_64F
    )

    return {

        "mean_intensity": round(
            float(image.mean()),
            2
        ),

        "ink_ratio_220": round(
            float(np.mean(image < 220)),
            4
        ),

        "edge_variance": round(
            float(laplacian.var()),
            2
        )

    }


# ==================================================
# CONTACT SHEET
# ==================================================

def save_contact_sheet(results):

    columns = [
        "original",
        "gamma_075",
        "gamma_085",
        "unsharp",
        "combined_075",
        "combined_085"
    ]

    rows = len(results)

    cell_width = 650
    cell_height = 105
    label_width = 145
    margin = 15

    sheet = Image.new(
        "RGB",
        (
            margin * 2
            + label_width
            + len(columns) * cell_width,
            margin * 2
            + rows * cell_height
        ),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    font = ImageFont.load_default()

    for j, name in enumerate(columns):

        x = (
            margin
            + label_width
            + j * cell_width
        )

        draw.text(
            (x + 10, 3),
            name,
            fill="black",
            font=font
        )

    for i, (filename, variants) in enumerate(
        results.items()
    ):

        y = margin + i * cell_height

        draw.text(
            (margin, y + 35),
            filename,
            fill="black",
            font=font
        )

        for j, name in enumerate(columns):

            image = Image.fromarray(
                variants[name]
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

    output = OUTPUT_DIR / "soft_ink_comparison.png"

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
    print("INKMORPH SOFT INK ENHANCEMENT")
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

        if image is None:

            raise RuntimeError(
                f"Cannot load: {filename}"
            )

        variants = create_variants(image)

        results[filename] = variants

        print("\nIMAGE:", filename)

        for name, processed in variants.items():

            prediction = recognize(
                recognizer,
                processed,
                vocabulary
            )

            stats = image_statistics(
                processed
            )

            output_path = (
                OUTPUT_DIR
                / f"{Path(filename).stem}_{name}.png"
            )

            cv2.imwrite(
                str(output_path),
                processed
            )

            print("\n", name.upper())

            print("OCR:", prediction)

            print("Mean intensity:", stats["mean_intensity"])

            print("Ink ratio:", stats["ink_ratio_220"])

            print("Edge variance:", stats["edge_variance"])

            records.append({

                "image": filename,

                "variant": name,

                "ocr": prediction,

                **stats

            })

    if not results:

        raise RuntimeError(
            "No images found."
        )

    save_contact_sheet(results)

    csv_path = (
        OUTPUT_DIR / "soft_ink_metrics.csv"
    )

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=records[0].keys()
        )

        writer.writeheader()

        writer.writerows(records)

    print("\n" + "=" * 65)

    print("SOFT INK EXPERIMENT COMPLETED")

    print("Output:", OUTPUT_DIR)

    print("=" * 65)


if __name__ == "__main__":
    main()

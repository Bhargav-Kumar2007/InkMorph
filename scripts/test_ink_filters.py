
from pathlib import Path
import sys

import cv2
import torch
import numpy as np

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

OUTPUT_DIR = ROOT / "evaluation/ink_filter_test"

CRNN_CHECKPOINT = ROOT / "checkpoints/crnn/best.pt"

IMAGES = [
    "prior_mean.png",
    "sample_1.png"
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
# FILTERS
# ==================================================

def gamma_filter(image, gamma=1.6):

    normalized = image.astype(
        np.float32
    ) / 255.0

    result = np.power(
        normalized,
        gamma
    )

    return np.clip(
        result * 255,
        0,
        255
    ).astype(np.uint8)


def otsu_filter(image):

    _, result = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return result


def adaptive_filter(image):

    return cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        8
    )


# ==================================================
# OCR
# ==================================================

@torch.inference_mode()
def recognize(model, image, vocabulary):

    height, width = image.shape

    if height != 64:
        raise ValueError(
            f"Expected image height 64, got {height}"
        )

    if width % 4 != 0:
        raise ValueError(
            f"Width must be divisible by 4, got {width}"
        )

    tensor = torch.from_numpy(
        image.astype(np.float32) / 255.0
    ).unsqueeze(0).unsqueeze(0)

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

    variants = {

        "original": lambda x: x,

        "gamma_1.6": lambda x: gamma_filter(x, 1.6),

        "otsu": otsu_filter,

        "adaptive": adaptive_filter

    }

    print("=" * 60)
    print("INKMORPH INK FILTER COMPARISON")
    print("=" * 60)

    for filename in IMAGES:

        path = INPUT_DIR / filename

        if not path.exists():

            print("\nMissing:", path)
            continue

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise RuntimeError(
                f"Could not load {filename}"
            )

        print("\n" + "=" * 60)
        print("IMAGE:", filename)
        print("=" * 60)

        print("\nOriginal dimensions:", image.shape)

        for name, function in variants.items():

            processed = function(image)

            output_path = (
                OUTPUT_DIR
                / f"{Path(filename).stem}_{name}.png"
            )

            cv2.imwrite(
                str(output_path),
                processed
            )

            text = recognize(
                recognizer,
                processed,
                vocabulary
            )

            print(f"\n{name.upper()}")

            print("CRNN:", text)

            print("Saved:", output_path)

    print("\n" + "=" * 60)

    print("FILTER COMPARISON COMPLETED")

    print("Output directory:", OUTPUT_DIR)

    print("=" * 60)


if __name__ == "__main__":
    main()

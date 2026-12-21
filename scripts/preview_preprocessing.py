
from pathlib import Path
import csv
import random

import cv2
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

IAM_ROOT = ROOT / "data" / "raw" / "iam"

MANIFEST = (
    ROOT
    / "data"
    / "processed"
    / "train_preprocessed.csv"
)

OUTPUT = ROOT / "outputs" / "preprocessing_comparison.png"


def main():

    with MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    if len(rows) < 12:
        raise RuntimeError("Not enough samples")

    samples = random.Random(42).sample(rows, 12)

    fig, axes = plt.subplots(
        12,
        2,
        figsize=(18, 24),
        squeeze=False
    )

    for i, row in enumerate(samples):

        original_path = IAM_ROOT / row["image_path"]

        processed_path = ROOT / row["processed_image_path"]

        original = cv2.imread(
            str(original_path),
            cv2.IMREAD_GRAYSCALE
        )

        processed = cv2.imread(
            str(processed_path),
            cv2.IMREAD_GRAYSCALE
        )

        if original is None or processed is None:
            raise RuntimeError(
                f"Could not load sample {row['line_id']}"
            )

        axes[i, 0].imshow(
            original,
            cmap="gray",
            vmin=0,
            vmax=255,
            aspect="auto"
        )

        axes[i, 0].set_title(
            f"Original | {row['line_id']}",
            fontsize=8
        )

        axes[i, 1].imshow(
            processed,
            cmap="gray",
            vmin=0,
            vmax=255,
            aspect="auto"
        )

        axes[i, 1].set_title(
            f"Processed | Height: {processed.shape[0]}",
            fontsize=8
        )

        for ax in axes[i]:
            ax.axis("off")

    plt.suptitle(
        "InkMorph: Original vs Processed Handwriting",
        fontsize=16
    )

    plt.tight_layout()

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        OUTPUT,
        dpi=150,
        bbox_inches="tight"
    )

    print("Saved:", OUTPUT)

    plt.show()


if __name__ == "__main__":
    main()


from pathlib import Path
import csv
import random

import matplotlib.pyplot as plt
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]

IAM_ROOT = PROJECT_ROOT / "data" / "raw" / "iam"

MANIFEST = PROJECT_ROOT / "data" / "processed" / "manifest.csv"

OUTPUT = PROJECT_ROOT / "outputs" / "iam_preview.png"


def main():

    with MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    # Initially inspect correctly segmented samples.

    rows = [
        row for row in rows
        if row["status"] == "ok"
    ]

    if len(rows) < 12:

        raise RuntimeError(
            "Insufficient usable rows for preview."
        )

    samples = random.Random(42).sample(
        rows,
        12
    )

    fig, axes = plt.subplots(
        6,
        2,
        figsize=(18, 16)
    )

    for ax, sample in zip(
        axes.flat,
        samples
    ):

        image_path = (
            IAM_ROOT / sample["image_path"]
        )

        image = Image.open(
            image_path
        ).convert("L")

        ax.imshow(
            image,
            cmap="gray"
        )

        title = (
            f"Line: {sample['line_id']}\n"
            f"Writer: {sample['writer_id']}\n"
            f"Text: {sample['transcription']}"
        )

        ax.set_title(
            title,
            fontsize=8
        )

        ax.axis("off")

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

    print("Preview saved:", OUTPUT)

    plt.show()


if __name__ == "__main__":

    main()

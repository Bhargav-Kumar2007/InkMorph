
from pathlib import Path
import csv

import cv2
import numpy as np


# --------------------------------------------
# CONFIGURATION
# --------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

IAM_ROOT = ROOT / "data" / "raw" / "iam"

SPLIT_ROOT = ROOT / "data" / "splits"

OUTPUT_ROOT = ROOT / "data" / "processed" / "images"

TARGET_HEIGHT = 64

SPLITS = [
    "train",
    "validation1",
    "validation2",
    "test",
]


# --------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------

def preprocess_image(image):

    original_height, original_width = image.shape

    if original_height <= 0 or original_width <= 0:
        raise ValueError("Invalid image dimensions")

    # Determine background brightness using border pixels.

    border = np.concatenate([
        image[0, :],
        image[-1, :],
        image[:, 0],
        image[:, -1]
    ])

    background_median = np.median(border)

    # Convert dark-background images into
    # white-background images if necessary.

    inverted = background_median < 127

    if inverted:
        image = 255 - image

    # Preserve aspect ratio.

    scale = TARGET_HEIGHT / original_height

    new_width = max(
        1,
        round(original_width * scale)
    )

    # Choose appropriate resizing interpolation.

    if scale < 1:
        interpolation = cv2.INTER_AREA
    else:
        interpolation = cv2.INTER_CUBIC

    resized = cv2.resize(
        image,
        (new_width, TARGET_HEIGHT),
        interpolation=interpolation
    )

    return resized, {
        "original_width": original_width,
        "original_height": original_height,
        "processed_width": new_width,
        "processed_height": TARGET_HEIGHT,
        "scale_factor": scale,
        "background_inverted": inverted
    }


# --------------------------------------------
# PROCESS ONE DATASET SPLIT
# --------------------------------------------

def process_split(split_name):

    input_csv = SPLIT_ROOT / f"{split_name}.csv"

    output_dir = OUTPUT_ROOT / split_name

    output_csv = (
        ROOT
        / "data"
        / "processed"
        / f"{split_name}_preprocessed.csv"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    with input_csv.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    processed_rows = []

    failed = 0

    widths = []

    inverted_count = 0

    print(f"\nProcessing {split_name.upper()}")
    print("Input samples:", len(rows))

    for index, row in enumerate(rows):

        source_path = IAM_ROOT / row["image_path"]

        if not source_path.exists():

            print("Missing image:", source_path)
            failed += 1
            continue

        image = cv2.imread(
            str(source_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            print("Could not read:", source_path)
            failed += 1
            continue

        try:

            processed, metadata = preprocess_image(image)

        except Exception as error:

            print("Processing failed:", row["line_id"], error)
            failed += 1
            continue

        line_id = row["line_id"]

        destination = output_dir / f"{line_id}.png"

        success = cv2.imwrite(
            str(destination),
            processed,
            [cv2.IMWRITE_PNG_COMPRESSION, 3]
        )

        if not success:

            print("Could not save:", destination)
            failed += 1
            continue

        # Retain the original dataset information.

        new_row = dict(row)

        new_row.update(metadata)

        new_row["processed_image_path"] = (
            destination.relative_to(ROOT).as_posix()
        )

        processed_rows.append(new_row)

        widths.append(metadata["processed_width"])

        if metadata["background_inverted"]:
            inverted_count += 1

        if (index + 1) % 500 == 0:

            print(
                f"Processed {index + 1}/{len(rows)}"
            )

    # ----------------------------------------
    # SAVE PROCESSED MANIFEST
    # ----------------------------------------

    if processed_rows:

        fieldnames = list(processed_rows[0].keys())

        with output_csv.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(processed_rows)

    # ----------------------------------------
    # REPORT
    # ----------------------------------------

    print("\nRESULT:", split_name.upper())

    print("Processed:", len(processed_rows))
    print("Failed:", failed)
    print("Background inverted:", inverted_count)

    if widths:

        print("Minimum width:", min(widths))
        print("Median width:", int(np.median(widths)))
        print("Maximum width:", max(widths))

    print("Saved manifest:", output_csv)


# --------------------------------------------
# MAIN
# --------------------------------------------

def main():

    print("=" * 50)
    print("INKMORPH IMAGE PREPROCESSING")
    print("=" * 50)

    for split in SPLITS:
        process_split(split)

    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    main()

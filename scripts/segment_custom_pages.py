
from pathlib import Path
import csv

import cv2
import numpy as np

from PIL import Image, ImageDraw


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data/custom_writer/raw"

OUTPUT_DIR = ROOT / "data/custom_writer/processed"

LINE_DIR = OUTPUT_DIR / "lines"

DEBUG_DIR = OUTPUT_DIR / "debug"

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
}


# ============================================================
# BACKGROUND NORMALIZATION
# ============================================================

def normalize_background(gray):

    height, width = gray.shape

    sigma = max(
        15.0,
        min(height, width) * 0.025
    )

    background = cv2.GaussianBlur(
        gray,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    corrected = (
        gray.astype(np.float32)
        * 255.0
        / np.maximum(background.astype(np.float32), 1.0)
    )

    low, high = np.percentile(
        corrected,
        [1, 99.8]
    )

    if high <= low:

        return gray.copy()

    corrected = (
        (corrected - low)
        / (high - low)
        * 255.0
    )

    return np.clip(
        corrected,
        0,
        255
    ).astype(np.uint8)


# ============================================================
# FOREGROUND DETECTION
# ============================================================

def create_ink_mask(gray):

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Remove tiny isolated noise components.

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )

    cleaned = np.zeros_like(binary)

    for i in range(1, count):

        area = stats[
            i,
            cv2.CC_STAT_AREA
        ]

        if area >= 5:

            cleaned[labels == i] = 255

    return cleaned


# ============================================================
# REMOVE LONG NOTEBOOK RULES
# ============================================================

def remove_horizontal_rules(binary):

    height, width = binary.shape

    kernel_width = max(
        50,
        width // 8
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_width, 1)
    )

    horizontal_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    cleaned = cv2.subtract(
        binary,
        horizontal_lines
    )

    return cleaned


# ============================================================
# SMOOTH HORIZONTAL PROJECTION
# ============================================================

def smooth_projection(projection):

    kernel = np.ones(
        5,
        dtype=np.float32
    ) / 5.0

    return np.convolve(
        projection,
        kernel,
        mode="same"
    )


# ============================================================
# FIND CONTIGUOUS REGIONS
# ============================================================

def find_regions(active_rows, max_gap):

    indices = np.where(active_rows)[0]

    if len(indices) == 0:

        return []

    regions = []

    start = indices[0]
    previous = indices[0]

    for current in indices[1:]:

        if current - previous > max_gap:

            regions.append(
                (int(start), int(previous))
            )

            start = current

        previous = current

    regions.append(
        (int(start), int(previous))
    )

    return regions


# ============================================================
# SEGMENT HANDWRITTEN LINES
# ============================================================

def segment_lines(gray, binary, original_bgr):

    height, width = gray.shape

    projection = np.count_nonzero(
        binary,
        axis=1
    ).astype(np.float32)

    smoothed = smooth_projection(
        projection
    )

    peak = float(
        smoothed.max()
    )

    if peak <= 0:

        return []

    # Dynamic threshold based on handwriting density.

    threshold = max(
        2.0,
        peak * 0.015,
        width * 0.0005
    )

    active_rows = (
        smoothed > threshold
    )

    max_gap = max(
        4,
        min(20, int(height * 0.004))
    )

    regions = find_regions(
        active_rows,
        max_gap
    )

    lines = []

    for y1, y2 in regions:

        line_height = y2 - y1 + 1

        if line_height < max(
            10,
            int(height * 0.003)
        ):
            continue

        band = binary[y1:y2 + 1]

        columns = np.where(
            np.count_nonzero(
                band,
                axis=0
            ) > 0
        )[0]

        if len(columns) == 0:
            continue

        x1 = int(columns[0])
        x2 = int(columns[-1])

        # Add margins around each line.

        y_margin = max(
            8,
            int(line_height * 0.25)
        )

        x_margin = max(
            10,
            int(width * 0.005)
        )

        x1 = max(0, x1 - x_margin)
        x2 = min(width - 1, x2 + x_margin)

        y1_crop = max(0, y1 - y_margin)
        y2_crop = min(height - 1, y2 + y_margin)

        # Use the original colour image for the actual crop.
        # The binary mask is only used to locate the line.
        crop = original_bgr[
            y1_crop:y2_crop + 1,
            x1:x2 + 1
        ]

        lines.append({

            "bbox": (
                x1,
                y1_crop,
                x2,
                y2_crop
            ),

            "image": crop

        })

    return lines


# ============================================================
# CONTACT SHEET
# ============================================================

def save_contact_sheet(line_records):

    if not line_records:
        return

    thumb_width = 1100
    thumb_height = 105
    label_width = 180
    margin = 15

    height = (
        margin * 2
        + len(line_records) * thumb_height
    )

    width = (
        margin * 2
        + label_width
        + thumb_width
    )

    sheet = Image.new(
        "RGB",
        (width, height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, record in enumerate(line_records):

        y = (
            margin
            + i * thumb_height
        )

        draw.text(
            (margin, y + 30),
            record["filename"],
            fill="black"
        )

        image = Image.open(
            record["path"]
        ).convert("L")

        image.thumbnail(
            (
                thumb_width - 20,
                thumb_height - 15
            ),
            Image.Resampling.LANCZOS
        )

        sheet.paste(
            image.convert("RGB"),
            (
                margin + label_width,
                y + (thumb_height - image.height) // 2
            )
        )

    path = DEBUG_DIR / "segmented_lines_contact_sheet.png"

    sheet.save(path)

    print("Contact sheet:", path)


# ============================================================
# PROCESS ONE PAGE
# ============================================================

def process_page(path, page_index):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise RuntimeError(
            f"Could not read {path}"
        )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    print("\nProcessing:", path.name)

    print("Original dimensions:", gray.shape)

    normalized = normalize_background(
        gray
    )

    binary = create_ink_mask(
        normalized
    )

    without_rules = remove_horizontal_rules(
        binary
    )

    lines = segment_lines(
        normalized,
        without_rules,
        image
    )

    # Annotated page preview.

    annotated = cv2.cvtColor(
        gray,
        cv2.COLOR_GRAY2BGR
    )

    page_name = path.stem

    page_line_records = []

    for line_index, line in enumerate(lines, start=1):

        x1, y1, x2, y2 = line["bbox"]

        crop = line["image"]

        filename = (
            f"{page_name}_line_{line_index:03d}.png"
        )

        output_path = LINE_DIR / filename

        cv2.imwrite(
            str(output_path),
            crop
        )

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 180, 0),
            3
        )

        cv2.putText(
            annotated,
            str(line_index),
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        page_line_records.append({

            "page": path.name,

            "line_number": line_index,

            "filename": filename,

            "path": str(output_path),

            "x1": x1,

            "y1": y1,

            "x2": x2,

            "y2": y2,

            "width": crop.shape[1],

            "height": crop.shape[0]

        })

    # Save diagnostic files.

    cv2.imwrite(
        str(DEBUG_DIR / f"{page_name}_normalized.png"),
        normalized
    )

    cv2.imwrite(
        str(DEBUG_DIR / f"{page_name}_binary.png"),
        without_rules
    )

    cv2.imwrite(
        str(DEBUG_DIR / f"{page_name}_segmented.png"),
        annotated
    )

    print("Detected lines:", len(lines))

    print(
        "Annotated preview:",
        DEBUG_DIR / f"{page_name}_segmented.png"
    )

    return page_line_records


# ============================================================
# MAIN
# ============================================================

def main():

    LINE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    DEBUG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted([
        path
        for path in INPUT_DIR.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    ])

    if not files:

        raise FileNotFoundError(
            "No page images found. Place JPG/PNG scans in "
            "data/custom_writer/raw/"
        )

    print("=" * 65)

    print("INKMORPH PERSONAL HANDWRITING INGESTION")

    print("=" * 65)

    print("Pages found:", len(files))

    all_records = []

    for page_index, path in enumerate(files, start=1):

        records = process_page(
            path,
            page_index
        )

        all_records.extend(records)

    # Save metadata.

    csv_path = OUTPUT_DIR / "custom_lines_manifest.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        if all_records:

            writer = csv.DictWriter(
                f,
                fieldnames=all_records[0].keys()
            )

            writer.writeheader()

            writer.writerows(all_records)

    save_contact_sheet(
        all_records
    )

    print("\n" + "=" * 65)

    print("HANDWRITING SEGMENTATION COMPLETED")

    print("Pages:", len(files))

    print("Total detected lines:", len(all_records))

    print("Line crops:", LINE_DIR)

    print("Debug previews:", DEBUG_DIR)

    print("Manifest:", csv_path)

    print("=" * 65)


if __name__ == "__main__":
    main()


from pathlib import Path
from collections import Counter
import csv
import xml.etree.ElementTree as ET


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IAM_ROOT = PROJECT_ROOT / "data" / "raw" / "iam"

IMAGE_ROOT = IAM_ROOT / "lines"
XML_ROOT = IAM_ROOT / "xml"
ASCII_ROOT = IAM_ROOT / "ascii"

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "manifest.csv"
)


# --------------------------------------------------
# STEP 1: LOAD XML WRITER INFORMATION
# --------------------------------------------------

def load_writer_mapping():

    writer_mapping = {}

    xml_files = list(XML_ROOT.rglob("*.xml"))

    print("Reading XML metadata...")
    print("XML files found:", len(xml_files))

    for xml_file in xml_files:

        try:
            root = ET.parse(xml_file).getroot()

            form_id = root.attrib.get(
                "id",
                xml_file.stem
            )

            writer_id = root.attrib.get("writer-id")

            if writer_id:

                writer_mapping[form_id] = writer_id

        except ET.ParseError as error:

            print("Invalid XML:", xml_file.name, error)

    print("Forms with writer IDs:", len(writer_mapping))

    return writer_mapping


# --------------------------------------------------
# STEP 2: INDEX ALL HANDWRITING IMAGES
# --------------------------------------------------

def load_image_mapping():

    image_mapping = {}

    image_files = [
        p for p in IMAGE_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() == ".png"
    ]

    print("\nIndexing handwriting images...")
    print("PNG files found:", len(image_files))

    duplicates = []

    for image_file in image_files:

        line_id = image_file.stem

        if line_id in image_mapping:

            duplicates.append(line_id)

        else:

            image_mapping[line_id] = image_file

    if duplicates:

        print("Duplicate image IDs:", len(duplicates))

    return image_mapping


# --------------------------------------------------
# STEP 3: FIND LINES.TXT
# --------------------------------------------------

def find_lines_file():

    candidates = list(
        ASCII_ROOT.rglob("lines.txt")
    )

    if not candidates:

        raise FileNotFoundError(
            "Could not find ascii/lines.txt"
        )

    if len(candidates) > 1:

        raise RuntimeError(
            "Multiple lines.txt files found. "
            "Inspect the ASCII directory."
        )

    return candidates[0]


# --------------------------------------------------
# STEP 4: PARSE TRANSCRIPTIONS AND MATCH SAMPLES
# --------------------------------------------------

def build_manifest():

    writer_mapping = load_writer_mapping()

    image_mapping = load_image_mapping()

    lines_file = find_lines_file()

    print("\nReading transcription file:", lines_file)

    rows = []

    malformed = 0
    missing_images = 0
    missing_writers = 0

    segmentation_counts = Counter()

    with lines_file.open(
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        for raw_line in file:

            raw_line = raw_line.strip()

            # Ignore metadata comments.

            if not raw_line or raw_line.startswith("#"):
                continue

            # maxsplit=8 preserves the complete
            # transcription in the last field.

            fields = raw_line.split(maxsplit=8)

            if len(fields) != 9:

                malformed += 1
                continue

            (
                line_id,
                status,
                graylevel,
                components,
                x,
                y,
                width,
                height,
                encoded_text
            ) = fields

            try:

                graylevel = int(graylevel)
                components = int(components)

                x = int(x)
                y = int(y)
                width = int(width)
                height = int(height)

            except ValueError:

                malformed += 1
                continue

            segmentation_counts[status] += 1

            # Derive the original form ID.
            # Example: a01-000u-00 -> a01-000u

            form_id = line_id.rsplit("-", 1)[0]

            # Retrieve image using its actual ID.

            image_file = image_mapping.get(line_id)

            if image_file is None:

                missing_images += 1
                continue

            # Retrieve writer identity from XML.

            writer_id = writer_mapping.get(form_id)

            if writer_id is None:

                missing_writers += 1
                continue

            # Replace word delimiters with spaces.

            transcription = " ".join(
                encoded_text.split("|")
            ).strip()

            if not transcription:

                malformed += 1
                continue

            # Save path relative to IAM root.

            relative_path = image_file.relative_to(
                IAM_ROOT
            ).as_posix()

            rows.append({

                "line_id": line_id,

                "form_id": form_id,

                "writer_id": writer_id,

                "status": status,

                "graylevel": graylevel,

                "components": components,

                "x": x,

                "y": y,

                "width": width,

                "height": height,

                "transcription": transcription,

                "image_path": relative_path,

                "is_usable": status.lower() == "ok"

            })

    # --------------------------------------------------
    # STEP 5: SAVE CSV
    # --------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    columns = [
        "line_id",
        "form_id",
        "writer_id",
        "status",
        "graylevel",
        "components",
        "x",
        "y",
        "width",
        "height",
        "transcription",
        "image_path",
        "is_usable"
    ]

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(rows)

    # --------------------------------------------------
    # STEP 6: PRINT DATASET REPORT
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("INKMORPH DATASET MANIFEST REPORT")
    print("=" * 55)

    print("Parsed segmentation records:", sum(segmentation_counts.values()))

    print("Matched samples:", len(rows))

    print("Missing images:", missing_images)

    print("Missing writers:", missing_writers)

    print("Malformed records:", malformed)

    print("\nSegmentation distribution:")

    for status, count in segmentation_counts.items():

        print(status, ":", count)

    usable_rows = [
        row for row in rows
        if row["is_usable"]
    ]

    print("\nUsable samples:", len(usable_rows))

    print(
        "Unique writers:",
        len(set(row["writer_id"] for row in rows))
    )

    print("\nFirst 5 manifest records:")

    for row in rows[:5]:

        print(
            row["line_id"],
            "|",
            row["writer_id"],
            "|",
            row["transcription"]
        )

    print("\nManifest saved to:")
    print(OUTPUT_FILE)

    print("\nMANIFEST BUILD COMPLETED")


if __name__ == "__main__":

    build_manifest()

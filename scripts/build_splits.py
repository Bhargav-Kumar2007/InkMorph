
from pathlib import Path
from collections import defaultdict
import csv
import sys


ROOT = Path(__file__).resolve().parents[1]

SPLIT_ROOT = (
    ROOT / "data" / "raw" / "iam" / "standard_splits"
)

MANIFEST = ROOT / "data" / "processed" / "manifest.csv"

OUTPUT = ROOT / "data" / "splits"

SPLIT_FILES = {
    "train": "trainset.txt",
    "validation1": "validationset1.txt",
    "validation2": "validationset2.txt",
    "test": "testset.txt",
}


def read_split_file(path):

    ids = []

    with path.open("r", encoding="utf-8-sig") as f:

        for line in f:

            line = line.strip()

            if not line or line.startswith("#"):
                continue

            line_id = line.split()[0]

            # Support paths or PNG filenames too.
            line_id = Path(line_id).stem

            ids.append(line_id)

    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs in {path.name}")

    return ids


def main():

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    if not SPLIT_ROOT.exists():
        raise FileNotFoundError(SPLIT_ROOT)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Locate all official split files.
    available_files = {
        p.name: p
        for p in SPLIT_ROOT.rglob("*.txt")
    }

    missing = [
        name for name in SPLIT_FILES.values()
        if name not in available_files
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing official split files: {missing}"
        )

    # Read the master manifest.
    with MANIFEST.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    manifest_map = {
        row["line_id"]: row
        for row in rows
    }

    if len(manifest_map) != len(rows):
        raise ValueError("Duplicate line IDs in manifest")

    print("Manifest records:", len(rows))

    # Load official partitions.
    split_ids = {
        name: read_split_file(available_files[filename])
        for name, filename in SPLIT_FILES.items()
    }

    # Check that no line occurs in multiple partitions.
    assigned = []

    for ids in split_ids.values():
        assigned.extend(ids)

    if len(assigned) != len(set(assigned)):
        raise ValueError("Line IDs overlap between splits")

    # Match each official ID with our manifest.
    split_rows = {}
    writer_sets = {}

    for split_name, ids in split_ids.items():

        matched = []
        missing_ids = []

        for line_id in ids:

            row = manifest_map.get(line_id)

            if row is None:
                missing_ids.append(line_id)
            else:
                matched.append(row)

        if missing_ids:
            raise ValueError(
                f"{split_name}: {len(missing_ids)} "
                f"IDs missing from manifest. "
                f"Examples: {missing_ids[:5]}"
            )

        # Keep only records with OK segmentation.
        usable = [
            row for row in matched
            if row["status"].lower() == "ok"
        ]

        split_rows[split_name] = usable

        writer_sets[split_name] = {
            row["writer_id"] for row in matched
        }

        print(f"\n{split_name.upper()}")
        print("Official IDs:", len(ids))
        print("Matched:", len(matched))
        print("Usable:", len(usable))
        print("Excluded non-OK:", len(matched) - len(usable))
        print("Unique writers:", len(writer_sets[split_name]))

        # Save individual clean split.
        output_file = OUTPUT / f"{split_name}.csv"

        with output_file.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(usable)

        print("Saved:", output_file)

    # Validate writer independence.
    names = list(writer_sets)

    print("\nWRITER INDEPENDENCE CHECK")
    print("=" * 40)

    valid = True

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            a = names[i]
            b = names[j]

            overlap = writer_sets[a] & writer_sets[b]

            print(f"{a} vs {b}: {len(overlap)} overlapping writers")

            if overlap:
                valid = False

    if not valid:
        raise RuntimeError("Writer overlap detected!")

    # Save master manifest with official split labels.
    labels = {}

    for name, ids in split_ids.items():
        for line_id in ids:
            labels[line_id] = name

    master_output = OUTPUT / "manifest_with_splits.csv"

    with master_output.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()) + ["official_split"]
        )

        writer.writeheader()

        for row in rows:

            enriched = dict(row)

            enriched["official_split"] = labels.get(
                row["line_id"],
                "unused"
            )

            writer.writerow(enriched)

    print("\n" + "=" * 45)
    print("DATASET SPLITS CREATED SUCCESSFULLY")
    print("Master:", master_output)
    print("=" * 45)


if __name__ == "__main__":
    main()

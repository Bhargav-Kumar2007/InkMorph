
from pathlib import Path
from collections import Counter
import csv
import statistics

ROOT = Path(__file__).resolve().parents[1]

SPLITS = [
    "train",
    "validation1",
    "validation2",
    "test"
]

REFERENCE_COUNTS = [1, 3, 5, 10, 16]


def main():

    for split in SPLITS:

        manifest = (
            ROOT
            / "data"
            / "processed"
            / f"{split}_preprocessed.csv"
        )

        with manifest.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            rows = list(csv.DictReader(f))

        writer_counts = Counter(
            row["writer_id"]
            for row in rows
        )

        counts = list(writer_counts.values())

        print("\n" + "=" * 55)
        print("SPLIT:", split.upper())
        print("=" * 55)

        print("Total lines:", len(rows))
        print("Unique writers:", len(writer_counts))

        print("Minimum lines per writer:", min(counts))
        print("Median lines per writer:", statistics.median(counts))
        print("Maximum lines per writer:", max(counts))

        print("\nREFERENCE AVAILABILITY")

        for k in REFERENCE_COUNTS:

            # K reference samples + 1 separate target.

            eligible = sum(
                count >= k + 1
                for count in counts
            )

            print(
                f"{k} references + 1 target: "
                f"{eligible}/{len(counts)} writers"
            )

        output = (
            ROOT
            / "outputs"
            / f"{split}_writer_counts.csv"
        )

        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "writer_id",
                "number_of_lines"
            ])

            for writer_id, count in sorted(
                writer_counts.items()
            ):

                writer.writerow([
                    writer_id,
                    count
                ])

        print("\nSaved:", output)


if __name__ == "__main__":
    main()

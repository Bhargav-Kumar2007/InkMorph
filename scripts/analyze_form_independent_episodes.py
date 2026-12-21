
from pathlib import Path
from collections import defaultdict
import csv

ROOT = Path(__file__).resolve().parents[1]

SPLITS = [
    "train",
    "validation1",
    "validation2",
    "test"
]

REFERENCE_COUNTS = [3, 5, 10]


def main():

    for split in SPLITS:

        path = (
            ROOT
            / "data"
            / "processed"
            / f"{split}_preprocessed.csv"
        )

        with path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            rows = list(csv.DictReader(f))

        writer_forms = defaultdict(
            lambda: defaultdict(list)
        )

        for row in rows:

            if row["status"].lower() != "ok":
                continue

            writer_forms[
                row["writer_id"]
            ][row["form_id"]].append(row["line_id"])

        print("\n" + "=" * 60)

        print("SPLIT:", split.upper())

        print("=" * 60)

        for k in REFERENCE_COUNTS:

            eligible_writers = 0
            valid_target_forms = 0

            for writer_id, forms in writer_forms.items():

                total_lines = sum(
                    len(ids)
                    for ids in forms.values()
                )

                writer_eligible = False

                for target_form, target_lines in forms.items():

                    reference_count = (
                        total_lines - len(target_lines)
                    )

                    if reference_count >= k:

                        writer_eligible = True
                        valid_target_forms += 1

                if writer_eligible:
                    eligible_writers += 1

            print(
                f"\n{k} references + separate-form target:"
            )

            print(
                "Eligible writers:",
                eligible_writers,
                "/",
                len(writer_forms)
            )

            print(
                "Valid target forms:",
                valid_target_forms
            )


if __name__ == "__main__":
    main()

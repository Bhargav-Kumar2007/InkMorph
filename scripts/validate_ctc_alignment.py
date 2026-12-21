
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from training.data_loader import (
    CharacterVocabulary,
    IAMLineDataset,
    minimum_ctc_steps
)


def main():

    vocab = CharacterVocabulary.load()

    splits = [
        "train",
        "validation1",
        "validation2",
        "test"
    ]

    total_invalid = 0

    for split in splits:

        csv_path = (
            ROOT
            / "data"
            / "processed"
            / f"{split}_preprocessed.csv"
        )

        dataset = IAMLineDataset(
            csv_path,
            vocab
        )

        invalid = []

        for row in dataset.rows:

            target = vocab.encode(
                row["transcription"]
            )

            required = minimum_ctc_steps(target)

            width = int(row["processed_width"])

            available = width // 4

            if available < required:

                invalid.append({
                    "line_id": row["line_id"],
                    "required": required,
                    "available": available
                })

        print("\n", split.upper())

        print("Total:", len(dataset))
        print("Invalid alignments:", len(invalid))

        if invalid:

            for item in invalid[:10]:
                print(item)

        total_invalid += len(invalid)

    if total_invalid:

        raise RuntimeError(
            f"Found {total_invalid} invalid CTC alignments."
        )

    print("\nALL CTC ALIGNMENTS ARE VALID")


if __name__ == "__main__":
    main()

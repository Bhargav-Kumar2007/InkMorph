
from pathlib import Path
import sys
import csv
from collections import Counter

import torch

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from training.data_loader import (
    CharacterVocabulary,
    create_dataloader
)


SPLITS = {
    "train": ROOT / "data/processed/train_preprocessed.csv",

    "validation1": ROOT / "data/processed/validation1_preprocessed.csv",

    "validation2": ROOT / "data/processed/validation2_preprocessed.csv",

    "test": ROOT / "data/processed/test_preprocessed.csv",
}


def read_rows(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def main():

    print("=" * 55)
    print("INKMORPH DATALOADER VERIFICATION")
    print("=" * 55)

    # Build vocabulary only from training transcriptions.
    train_rows = read_rows(SPLITS["train"])

    train_texts = [
        row["transcription"]
        for row in train_rows
    ]

    vocab = CharacterVocabulary.from_training_texts(
        train_texts
    )

    print("\nCHARACTER VOCABULARY")

    print("Number of CTC classes:", len(vocab))
    print("Blank index:", vocab.blank_index)

    print("Characters:", repr("".join(vocab.characters)))

    # Check validation and test character coverage.
    for split_name, path in SPLITS.items():

        rows = read_rows(path)

        unknown = Counter()

        for row in rows:

            for char in row["transcription"]:

                if char not in vocab.char_to_idx:
                    unknown[char] += 1

        print(
            f"\n{split_name}: "
            f"{len(rows)} records"
        )

        if unknown:

            print("UNSUPPORTED CHARACTERS:")

            for char, count in unknown.most_common():
                print(repr(char), count)

            raise ValueError(
                f"Vocabulary does not cover {split_name}"
            )

    vocab.save()

    print("\nVocabulary saved:", ROOT / "data/processed/vocab.json")

    # Verify a batch from every split.

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nGPU:", device)

    for split_name, csv_path in SPLITS.items():

        print("\n" + "-" * 50)
        print("TESTING:", split_name.upper())

        dataset, loader = create_dataloader(
            csv_path=csv_path,
            vocabulary=vocab,
            batch_size=4,
            shuffle=(split_name == "train")
        )

        batch = next(iter(loader))

        images = batch["images"]

        print("Dataset size:", len(dataset))

        print("Image batch shape:", tuple(images.shape))

        print("Image dtype:", images.dtype)

        print("Image range:", (
            images.min().item(),
            images.max().item()
        ))

        print(
            "Original widths:",
            batch["original_widths"].tolist()
        )

        print(
            "CNN input lengths:",
            batch["input_lengths"].tolist()
        )

        print(
            "Target lengths:",
            batch["target_lengths"].tolist()
        )

        # Measure padding efficiency.

        actual_width = (
            batch["original_widths"].sum().item()
        )

        padded_width = (
            images.shape[0] * images.shape[-1]
        )

        efficiency = (
            actual_width / padded_width
        ) * 100

        print(
            f"Width utilization: {efficiency:.2f}%"
        )

        print("\nSample labels:")

        for line_id, writer, text in zip(
            batch["line_ids"],
            batch["writer_ids"],
            batch["texts"]
        ):

            print(
                f"{line_id} | "
                f"Writer {writer} | "
                f"{text}"
            )

        # Test actual GPU transfer.

        gpu_images = images.to(
            device,
            non_blocking=True
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        print("GPU transfer:", gpu_images.device)

    print("\n" + "=" * 55)
    print("DATALOADER VERIFICATION PASSED")
    print("=" * 55)


if __name__ == "__main__":
    main()

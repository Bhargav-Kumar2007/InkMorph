
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from training.data_loader import CharacterVocabulary

from training.episodes import create_episode_loader


def main():

    vocabulary = CharacterVocabulary.load()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # ------------------------------------------------
    # MIXED TRAINING
    # ------------------------------------------------

    train_csv = (
        ROOT / "data/processed/train_preprocessed.csv"
    )

    print("\nMIXED TRAINING PROTOCOL")

    dataset, loader = create_episode_loader(
        train_csv,
        vocabulary,
        num_references=5,
        batch_size=2,
        training=True,
        shuffle=False,
        mode="mixed",
        cross_form_probability=0.5,
        episodes_per_writer=4
    )

    print("Eligible writers:", len(dataset.eligible_writers))
    print("Episodes per epoch:", len(dataset))

    assert len(dataset) == 1024

    mode_counts = {
        "standard": 0,
        "cross_form": 0
    }

    for batch_number, batch in enumerate(loader):

        # Inspect several batches only.

        for mode in batch["sampling_modes"]:

            mode_counts[mode] += 1

        for i, mode in enumerate(batch["sampling_modes"]):

            target_id = batch["target_line_ids"][i]

            support_ids = batch["support_line_ids"][i]

            target_form = batch["target_form_ids"][i]

            support_forms = batch["support_form_ids"][i]

            assert target_id not in support_ids

            assert len(support_ids) == 5

            assert len(set(support_ids)) == 5

            if mode == "cross_form":

                assert target_form not in support_forms

        if batch_number >= 19:
            break

    print("First 20 batches checked.")
    print("Sampling modes:", mode_counts)

    # ------------------------------------------------
    # VALIDATION AND TEST PROTOCOLS
    # ------------------------------------------------

    split_names = [
        "validation1",
        "validation2",
        "test"
    ]

    expected = {
        "validation1": (41, 28),
        "validation2": (39, 33),
        "test": (92, 31)
    }

    for split in split_names:

        csv_path = (
            ROOT
            / "data"
            / "processed"
            / f"{split}_preprocessed.csv"
        )

        print("\n" + "=" * 55)

        print("SPLIT:", split.upper())

        standard_dataset, _ = create_episode_loader(
            csv_path,
            vocabulary,
            num_references=5,
            batch_size=2,
            training=False,
            shuffle=False,
            mode="standard"
        )

        strict_dataset, strict_loader = create_episode_loader(
            csv_path,
            vocabulary,
            num_references=5,
            batch_size=2,
            training=False,
            shuffle=False,
            mode="cross_form"
        )

        standard_count = len(standard_dataset)
        strict_count = len(strict_dataset)

        print("Standard writers:", standard_count)
        print("Cross-form writers:", strict_count)

        assert (
            standard_count,
            strict_count
        ) == expected[split]

        # Verify strict form isolation on every episode.

        checked = 0

        for batch in strict_loader:

            for i in range(len(batch["writer_ids"])):

                target_form = batch["target_form_ids"][i]

                support_forms = batch["support_form_ids"][i]

                target_id = batch["target_line_ids"][i]

                support_ids = batch["support_line_ids"][i]

                assert target_form not in support_forms

                assert target_id not in support_ids

                checked += 1

        print("Strict episodes checked:", checked)
        print("No target-form leakage.")

    print("\nGPU:", device)

    print("\nALL EPISODE TESTS PASSED")


if __name__ == "__main__":
    main()

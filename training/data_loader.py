
from pathlib import Path
from collections import Counter
import csv
import json
import math
import random
import string

import cv2
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader, Sampler


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

VOCAB_PATH = ROOT / "data" / "processed" / "vocab.json"

IMAGE_HEIGHT = 64

# The planned CRNN will downsample width twice:
# 2x horizontal pooling + 2x horizontal pooling.

WIDTH_REDUCTION = 4


# --------------------------------------------------
# CHARACTER VOCABULARY
# --------------------------------------------------

class CharacterVocabulary:

    def __init__(self, characters):

        self.characters = list(characters)

        if len(self.characters) != len(set(self.characters)):
            raise ValueError("Duplicate characters in vocabulary")

        # CTC blank is always index 0.

        self.blank_index = 0

        self.char_to_idx = {
            char: index + 1
            for index, char in enumerate(self.characters)
        }

        self.idx_to_char = {
            index + 1: char
            for index, char in enumerate(self.characters)
        }

    @classmethod
    def from_training_texts(cls, texts):

        # Include standard printable English characters.

        base_chars = (
            string.ascii_letters
            + string.digits
            + string.punctuation
            + " "
        )

        chars = set(base_chars)

        for text in texts:
            chars.update(text)

        return cls(sorted(chars))

    def encode(self, text):

        unknown = set(text) - set(self.char_to_idx)

        if unknown:
            raise ValueError(
                f"Unknown characters: {unknown}"
            )

        return [
            self.char_to_idx[char]
            for char in text
        ]

    def save(self, path=VOCAB_PATH):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "blank_index": self.blank_index,
            "characters": self.characters
        }

        with path.open("w", encoding="utf-8") as f:

            json.dump(
                data,
                f,
                ensure_ascii=False,
                indent=2
            )

    @classmethod
    def load(cls, path=VOCAB_PATH):

        with path.open(
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

        return cls(data["characters"])

    def __len__(self):

        return len(self.characters) + 1


# --------------------------------------------------
# DATASET
# --------------------------------------------------

class IAMLineDataset(Dataset):

    def __init__(self, csv_path, vocabulary):

        self.csv_path = Path(csv_path)

        with self.csv_path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            self.rows = list(csv.DictReader(f))

        self.rows = [
            row for row in self.rows
            if row["status"].lower() == "ok"
        ]

        self.vocabulary = vocabulary

        self.widths = [
            int(row["processed_width"])
            for row in self.rows
        ]

        print(
            f"Loaded {len(self.rows)} samples "
            f"from {self.csv_path.name}"
        )

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows[index]

        image_path = ROOT / row["processed_image_path"]

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            raise RuntimeError(
                f"Could not read image: {image_path}"
            )

        if image.shape[0] != IMAGE_HEIGHT:

            raise ValueError(
                f"Unexpected height: {image.shape}"
            )

        # Keep original grayscale information.
        # White background = 1, dark ink = 0.

        image = image.astype(
            np.float32
        ) / 255.0

        image = torch.from_numpy(
            image.copy()
        ).unsqueeze(0)

        text = row["transcription"]

        target = torch.tensor(
            self.vocabulary.encode(text),
            dtype=torch.long
        )

        return {
            "image": image,
            "target": target,
            "text": text,
            "line_id": row["line_id"],
            "writer_id": row["writer_id"],
            "width": image.shape[-1]
        }


# --------------------------------------------------
# WIDTH-AWARE BATCH SAMPLER
# --------------------------------------------------

class WidthBucketBatchSampler(Sampler):

    def __init__(
        self,
        dataset,
        batch_size=4,
        shuffle=True,
        bucket_multiplier=20,
        seed=42
    ):

        self.dataset = dataset

        self.batch_size = batch_size

        self.shuffle = shuffle

        self.bucket_multiplier = bucket_multiplier

        self.seed = seed

        self.epoch = 0

    def __iter__(self):

        rng = random.Random(
            self.seed + self.epoch
        )

        indices = list(
            range(len(self.dataset))
        )

        if self.shuffle:
            rng.shuffle(indices)

        pool_size = (
            self.batch_size
            * self.bucket_multiplier
        )

        batches = []

        for start in range(0, len(indices), pool_size):

            pool = indices[
                start:start + pool_size
            ]

            # Group similar-width images.

            pool.sort(
                key=lambda i: self.dataset.widths[i]
            )

            for j in range(
                0,
                len(pool),
                self.batch_size
            ):

                batch = pool[
                    j:j + self.batch_size
                ]

                if batch:
                    batches.append(batch)

        if self.shuffle:

            rng.shuffle(batches)

        self.epoch += 1

        yield from batches

    def __len__(self):

        return math.ceil(
            len(self.dataset) / self.batch_size
        )


# --------------------------------------------------
# CTC COLLATE FUNCTION
# --------------------------------------------------

def minimum_ctc_steps(target):

    # Every pair of consecutive identical characters
    # needs an intervening blank timestep.

    repeats = sum(
        target[i] == target[i - 1]
        for i in range(1, len(target))
    )

    return len(target) + repeats


def make_collate_fn(vocabulary):

    def collate(batch):

        images = [
            item["image"]
            for item in batch
        ]

        targets = [
            item["target"]
            for item in batch
        ]

        widths = [
            item["width"]
            for item in batch
        ]

        max_width = max(widths)

        # Pad width to a multiple of 4.

        padded_width = (
            (max_width + WIDTH_REDUCTION - 1)
            // WIDTH_REDUCTION
        ) * WIDTH_REDUCTION

        batch_images = torch.ones(
            len(batch),
            1,
            IMAGE_HEIGHT,
            padded_width,
            dtype=torch.float32
        )

        for i, image in enumerate(images):

            width = image.shape[-1]

            batch_images[
                i, :, :, :width
            ] = image

        target_lengths = torch.tensor(
            [len(t) for t in targets],
            dtype=torch.long
        )

        flat_targets = torch.cat(targets)

        input_lengths = torch.tensor(
            [
                width // WIDTH_REDUCTION
                for width in widths
            ],
            dtype=torch.long
        )

        # Verify CTC alignment feasibility.

        for i, target in enumerate(targets):

            required = minimum_ctc_steps(
                target.tolist()
            )

            available = input_lengths[i].item()

            if available < required:

                raise ValueError(
                    f"Impossible CTC alignment for "
                    f"{batch[i]['line_id']}: "
                    f"requires {required}, has {available}"
                )

        return {
            "images": batch_images,
            "targets": flat_targets,
            "target_lengths": target_lengths,
            "input_lengths": input_lengths,
            "texts": [item["text"] for item in batch],
            "line_ids": [item["line_id"] for item in batch],
            "writer_ids": [item["writer_id"] for item in batch],
            "original_widths": torch.tensor(
                widths,
                dtype=torch.long
            )
        }

    return collate


# --------------------------------------------------
# DATALOADER FACTORY
# --------------------------------------------------

def create_dataloader(
    csv_path,
    vocabulary,
    batch_size=4,
    shuffle=True
):

    dataset = IAMLineDataset(
        csv_path,
        vocabulary
    )

    batch_sampler = WidthBucketBatchSampler(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=make_collate_fn(vocabulary),
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return dataset, loader

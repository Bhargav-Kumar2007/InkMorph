
from pathlib import Path
from collections import defaultdict
import csv
import math
import random

import cv2
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader
from training.data_loader import CharacterVocabulary


ROOT = Path(__file__).resolve().parents[1]

IMAGE_HEIGHT = 64
REFERENCE_WIDTH = 512
GENERATOR_WIDTH_MULTIPLE = 16


class IAMFewShotEpisodeDataset(Dataset):

    def __init__(
        self,
        csv_path,
        vocabulary,
        num_references=5,
        training=True,
        seed=42,
        mode="standard",
        cross_form_probability=0.5,
        episodes_per_writer=1
    ):

        if mode not in ("standard", "cross_form", "mixed"):
            raise ValueError("Invalid episode mode")

        self.vocabulary = vocabulary
        self.num_references = num_references
        self.training = training
        self.seed = seed
        self.mode = mode

        self.cross_form_probability = cross_form_probability
        self.episodes_per_writer = episodes_per_writer

        with Path(csv_path).open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            rows = list(csv.DictReader(f))

        self.rows = [
            row for row in rows
            if row["status"].lower() == "ok"
        ]

        self.writer_forms = defaultdict(
            lambda: defaultdict(list)
        )

        self.writer_indices = defaultdict(list)

        for index, row in enumerate(self.rows):

            writer = row["writer_id"]
            form = row["form_id"]

            self.writer_indices[writer].append(index)

            self.writer_forms[writer][form].append(index)

        self.eligible_standard = []

        self.eligible_cross_form = []

        self.cross_form_targets = {}

        for writer, indices in self.writer_indices.items():

            if len(indices) >= self.num_references + 1:

                self.eligible_standard.append(writer)

            valid_target_forms = []

            for target_form, target_indices in self.writer_forms[writer].items():

                reference_indices = [
                    i for i in indices
                    if self.rows[i]["form_id"] != target_form
                ]

                if len(reference_indices) >= self.num_references:

                    valid_target_forms.append(target_form)

            if valid_target_forms:

                self.eligible_cross_form.append(writer)

                self.cross_form_targets[writer] = valid_target_forms

        if mode == "standard":

            self.eligible_writers = self.eligible_standard

        elif mode == "cross_form":

            self.eligible_writers = self.eligible_cross_form

        else:

            self.eligible_writers = self.eligible_standard

        if not self.eligible_writers:

            raise ValueError("No eligible writers found")

        self.epoch = 0

        print("\nFEW-SHOT DATASET")
        print("Mode:", mode)
        print("Reference count:", num_references)
        print("Total writers:", len(self.writer_indices))
        print("Standard eligible:", len(self.eligible_standard))
        print("Cross-form eligible:", len(self.eligible_cross_form))
        print("Active eligible:", len(self.eligible_writers))

    def __len__(self):

        if self.training:

            return (
                len(self.eligible_writers)
                * self.episodes_per_writer
            )

        return len(self.eligible_writers)

    def set_epoch(self, epoch):

        self.epoch = epoch

    def _load_image(self, row):

        path = ROOT / row["processed_image_path"]

        image = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:

            raise RuntimeError(
                f"Cannot load image: {path}"
            )

        if image.shape[0] != IMAGE_HEIGHT:

            raise ValueError(
                f"Unexpected height: {image.shape}"
            )

        return image

    def _load_reference(self, row, rng):

        image = self._load_image(row)

        width = image.shape[1]

        if width > REFERENCE_WIDTH:

            if self.training:

                left = rng.randint(
                    0,
                    width - REFERENCE_WIDTH
                )

            else:

                left = (
                    width - REFERENCE_WIDTH
                ) // 2

            image = image[
                :,
                left:left + REFERENCE_WIDTH
            ]

            valid_width = REFERENCE_WIDTH

        else:

            valid_width = width

            padded = np.full(
                (IMAGE_HEIGHT, REFERENCE_WIDTH),
                255,
                dtype=np.uint8
            )

            padded[:, :width] = image

            image = padded

        image = image.astype(np.float32) / 255.0

        return (
            torch.from_numpy(image.copy()).unsqueeze(0),
            valid_width
        )

    def _load_target(self, row):

        image = self._load_image(row)

        width = image.shape[1]

        image = image.astype(np.float32) / 255.0

        return (
            torch.from_numpy(image.copy()).unsqueeze(0),
            width
        )

    def __getitem__(self, index):

        writer_index = index % len(self.eligible_writers)

        writer = self.eligible_writers[writer_index]

        rng = random.Random(
            self.seed
            + self.epoch * 1000003
            + index
        )

        writer_indices = self.writer_indices[writer]

        writer_forms = self.writer_forms[writer]

        available_cross_forms = self.cross_form_targets.get(
            writer,
            []
        )

        if self.mode == "cross_form":

            use_cross_form = True

        elif self.mode == "mixed":

            use_cross_form = (
                bool(available_cross_forms)
                and rng.random() < self.cross_form_probability
            )

        else:

            use_cross_form = False

        if use_cross_form:

            target_form = rng.choice(
                available_cross_forms
            )

            target_index = rng.choice(
                writer_forms[target_form]
            )

            reference_candidates = [
                i for i in writer_indices
                if self.rows[i]["form_id"] != target_form
            ]

        else:

            target_index = rng.choice(
                writer_indices
            )

            target_form = self.rows[target_index]["form_id"]

            reference_candidates = [
                i for i in writer_indices
                if i != target_index
            ]

        reference_indices = rng.sample(
            reference_candidates,
            self.num_references
        )

        reference_rows = [
            self.rows[i]
            for i in reference_indices
        ]

        target_row = self.rows[target_index]

        support_images = []
        support_widths = []
        support_ids = []
        support_form_ids = []

        for row in reference_rows:

            image, width = self._load_reference(
                row,
                rng
            )

            support_images.append(image)
            support_widths.append(width)
            support_ids.append(row["line_id"])
            support_form_ids.append(row["form_id"])

        target_image, target_width = self._load_target(
            target_row
        )

        text = target_row["transcription"]

        tokens = torch.tensor(
            self.vocabulary.encode(text),
            dtype=torch.long
        )

        if target_row["line_id"] in support_ids:

            raise RuntimeError("Target leakage detected")

        if use_cross_form and target_form in support_form_ids:

            raise RuntimeError("Cross-form isolation violated")

        return {

            "support_images": torch.stack(support_images),

            "support_widths": torch.tensor(
                support_widths,
                dtype=torch.long
            ),

            "target_image": target_image,

            "target_width": target_width,

            "text_tokens": tokens,

            "text": text,

            "writer_id": writer,

            "target_line_id": target_row["line_id"],

            "target_form_id": target_form,

            "support_line_ids": support_ids,

            "support_form_ids": support_form_ids,

            "sampling_mode": (
                "cross_form" if use_cross_form else "standard"
            )
        }


def collate_episodes(batch):

    batch_size = len(batch)

    max_target_width = max(
        item["target_width"]
        for item in batch
    )

    padded_width = (
        math.ceil(
            max_target_width / GENERATOR_WIDTH_MULTIPLE
        ) * GENERATOR_WIDTH_MULTIPLE
    )

    support_images = torch.stack([
        item["support_images"]
        for item in batch
    ])

    support_widths = torch.stack([
        item["support_widths"]
        for item in batch
    ])

    target_images = torch.ones(
        batch_size,
        1,
        IMAGE_HEIGHT,
        padded_width
    )

    for i, item in enumerate(batch):

        width = item["target_width"]

        target_images[
            i, :, :, :width
        ] = item["target_image"]

    text_lengths = torch.tensor(
        [len(item["text_tokens"]) for item in batch],
        dtype=torch.long
    )

    max_length = text_lengths.max().item()

    text_tokens = torch.zeros(
        batch_size,
        max_length,
        dtype=torch.long
    )

    for i, item in enumerate(batch):

        tokens = item["text_tokens"]

        text_tokens[i, :len(tokens)] = tokens

    return {

        "support_images": support_images,

        "support_widths": support_widths,

        "target_images": target_images,

        "target_widths": torch.tensor(
            [item["target_width"] for item in batch],
            dtype=torch.long
        ),

        "text_tokens": text_tokens,

        "text_lengths": text_lengths,

        "texts": [item["text"] for item in batch],

        "writer_ids": [item["writer_id"] for item in batch],

        "target_line_ids": [
            item["target_line_id"] for item in batch
        ],

        "target_form_ids": [
            item["target_form_id"] for item in batch
        ],

        "support_line_ids": [
            item["support_line_ids"] for item in batch
        ],

        "support_form_ids": [
            item["support_form_ids"] for item in batch
        ],

        "sampling_modes": [
            item["sampling_mode"] for item in batch
        ]

    }


def create_episode_loader(
    csv_path,
    vocabulary,
    num_references=5,
    batch_size=2,
    training=True,
    shuffle=True,
    mode="standard",
    cross_form_probability=0.5,
    episodes_per_writer=1,
    seed=42
):

    dataset = IAMFewShotEpisodeDataset(
        csv_path=csv_path,
        vocabulary=vocabulary,
        num_references=num_references,
        training=training,
        seed=seed,
        mode=mode,
        cross_form_probability=cross_form_probability,
        episodes_per_writer=episodes_per_writer
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_episodes,
        pin_memory=torch.cuda.is_available()
    )

    return dataset, loader

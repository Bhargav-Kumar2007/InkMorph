
from pathlib import Path
from collections import defaultdict
import csv
import random
import math

import cv2
import numpy as np
import torch

from torch.utils.data import Dataset, Sampler


ROOT = Path(__file__).resolve().parents[1]

IMAGE_HEIGHT = 64
CROP_WIDTH = 512


class IAMStyleDataset(Dataset):

    def __init__(
        self,
        csv_path,
        writer_to_label=None,
        training=True
    ):

        self.csv_path = Path(csv_path)
        self.training = training
        self.writer_to_label = writer_to_label or {}

        with self.csv_path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            rows = list(csv.DictReader(f))

        self.rows = [
            row for row in rows
            if row["status"].lower() == "ok"
        ]

        # Group samples by writer.

        self.writer_indices = defaultdict(list)

        for index, row in enumerate(self.rows):

            self.writer_indices[
                row["writer_id"]
            ].append(index)

        print(
            f"Style dataset: {len(self.rows)} lines, "
            f"{len(self.writer_indices)} writers"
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
                f"Cannot load image: {image_path}"
            )

        height, width = image.shape

        if height != IMAGE_HEIGHT:
            raise ValueError(
                f"Unexpected image height: {height}"
            )

        # Random crop during training.
        # Center crop during validation.

        if width > CROP_WIDTH:

            if self.training:

                left = random.randint(
                    0,
                    width - CROP_WIDTH
                )

            else:

                left = (
                    width - CROP_WIDTH
                ) // 2

            image = image[
                :,
                left:left + CROP_WIDTH
            ]

            valid_width = CROP_WIDTH

        else:

            valid_width = width

            # White padding on the right.

            padded = np.full(
                (IMAGE_HEIGHT, CROP_WIDTH),
                255,
                dtype=np.uint8
            )

            padded[:, :width] = image

            image = padded

        image = (
            image.astype(np.float32) / 255.0
        )

        image_tensor = torch.from_numpy(
            image.copy()
        ).unsqueeze(0)

        writer_id = row["writer_id"]

        writer_label = self.writer_to_label.get(
            writer_id,
            -1
        )

        return {
            "image": image_tensor,
            "writer_label": writer_label,
            "writer_id": writer_id,
            "line_id": row["line_id"],
            "valid_width": valid_width
        }


class WriterPKBatchSampler(Sampler):

    def __init__(
        self,
        dataset,
        writers_per_batch=8,
        samples_per_writer=2,
        seed=42
    ):

        self.dataset = dataset

        self.P = writers_per_batch
        self.K = samples_per_writer

        self.seed = seed
        self.epoch = 0

        self.eligible_writers = [
            writer
            for writer, indices
            in dataset.writer_indices.items()
            if len(indices) >= self.K
        ]

        if len(self.eligible_writers) < self.P:

            raise ValueError(
                "Insufficient writers for P-K sampling"
            )

        self.num_batches = math.ceil(
            len(dataset) / (self.P * self.K)
        )

        print(
            f"Eligible writers: {len(self.eligible_writers)}"
        )

        print(
            f"P-K configuration: {self.P} x {self.K}"
        )

    def __iter__(self):

        rng = random.Random(
            self.seed + self.epoch
        )

        self.epoch += 1

        for _ in range(self.num_batches):

            selected_writers = rng.sample(
                self.eligible_writers,
                self.P
            )

            batch = []

            for writer in selected_writers:

                indices = self.dataset.writer_indices[
                    writer
                ]

                selected_indices = rng.sample(
                    indices,
                    self.K
                )

                batch.extend(selected_indices)

            yield batch

    def __len__(self):
        return self.num_batches

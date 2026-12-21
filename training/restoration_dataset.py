"""Paired line-patch dataset and writer-balanced sampling helpers."""
from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, WeightedRandomSampler


REQUIRED_COLUMNS = {
    "sample_id", "split", "line_id", "writer_id", "input_path", "target_path"
}


def read_manifest(manifest_path: Path) -> List[dict]:
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with manifest_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Manifest contains no rows: {manifest_path}")
    return rows


def writer_sample_weights(writer_ids: List[str]) -> torch.DoubleTensor:
    """Return inverse-frequency weights so each writer has equal total weight."""
    if not writer_ids:
        raise ValueError("Cannot calculate writer weights for an empty dataset")
    counts = Counter(str(writer_id) for writer_id in writer_ids)
    return torch.tensor([1.0 / counts[str(writer_id)] for writer_id in writer_ids], dtype=torch.double)


def make_writer_balanced_sampler(writer_ids: List[str], seed: int) -> WeightedRandomSampler:
    weights = writer_sample_weights(writer_ids)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(writer_ids),
        replacement=True,
        generator=generator,
    )


class PairedLinePatchDataset(Dataset):
    """Loads aligned RGB line pairs and returns fixed-size horizontal patches.

    Training returns one random patch per selected line pair on every access.
    Evaluation deterministically tiles long lines with overlapping crops.
    """

    def __init__(
        self,
        manifest_path: Path,
        data_root: Path,
        split: str,
        patch_height: int = 128,
        patch_width: int = 256,
        training: bool = False,
        validation_stride: int = 192,
    ) -> None:
        self.data_root = Path(data_root).resolve()
        self.split = split
        self.patch_height = int(patch_height)
        self.patch_width = int(patch_width)
        self.training = bool(training)
        self.validation_stride = int(validation_stride)
        if self.patch_height < 32 or self.patch_width < 64:
            raise ValueError("Patch dimensions are too small; use at least 32x64")
        if self.validation_stride < 1 or self.validation_stride > self.patch_width:
            raise ValueError("validation_stride must be between 1 and patch_width")

        all_rows = read_manifest(manifest_path)
        self.rows = [row for row in all_rows if row["split"].strip() == split]
        if not self.rows:
            raise ValueError(f"No rows for split '{split}' in {manifest_path}")
        self.writer_ids = [row["writer_id"].strip() for row in self.rows]
        self.index: List[Tuple[int, int]] = []

        # Validate each aligned pair and calculate deterministic validation tiles.
        for row_index, row in enumerate(self.rows):
            input_path = self._resolve(row["input_path"])
            target_path = self._resolve(row["target_path"])
            if not input_path.is_file():
                raise FileNotFoundError(f"Missing input image for {row['sample_id']}: {input_path}")
            if not target_path.is_file():
                raise FileNotFoundError(f"Missing target image for {row['sample_id']}: {target_path}")
            with Image.open(input_path) as image:
                input_size = ImageOps.exif_transpose(image).size
            with Image.open(target_path) as image:
                target_size = ImageOps.exif_transpose(image).size
            if input_size != target_size:
                raise ValueError(
                    f"Input/target size mismatch for {row['sample_id']}: "
                    f"{input_size} vs {target_size}"
                )
            resized_width = max(1, round(input_size[0] * self.patch_height / input_size[1]))
            if self.training:
                self.index.append((row_index, -1))
            else:
                starts = self._tile_starts(resized_width)
                self.index.extend((row_index, start) for start in starts)

    def _resolve(self, relative_path: str) -> Path:
        # Manifest paths are relative to the synthetic dataset root.
        normalized = str(relative_path).replace("\\", "/")
        path = (self.data_root / normalized).resolve()
        try:
            path.relative_to(self.data_root)
        except ValueError as exc:
            raise ValueError(f"Manifest path escapes dataset root: {relative_path}") from exc
        return path

    def _tile_starts(self, resized_width: int) -> List[int]:
        if resized_width <= self.patch_width:
            return [0]
        last = resized_width - self.patch_width
        starts = list(range(0, last + 1, self.validation_stride))
        if starts[-1] != last:
            starts.append(last)
        return starts

    def __len__(self) -> int:
        return len(self.index)

    @staticmethod
    def _to_tensor(image: Image.Image) -> torch.Tensor:
        array = np.asarray(image, dtype=np.uint8).copy()
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)

    def __getitem__(self, item: int):
        row_index, fixed_start = self.index[item]
        row = self.rows[row_index]
        input_path = self._resolve(row["input_path"])
        target_path = self._resolve(row["target_path"])

        with Image.open(input_path) as image:
            input_image = ImageOps.exif_transpose(image).convert("RGB")
        with Image.open(target_path) as image:
            target_image = ImageOps.exif_transpose(image).convert("RGB")

        if input_image.size != target_image.size:
            raise ValueError(f"Pair dimensions changed after loading: {row['sample_id']}")

        original_width, original_height = input_image.size
        resized_width = max(1, round(original_width * self.patch_height / original_height))
        new_size = (resized_width, self.patch_height)
        resampling = Image.Resampling.LANCZOS
        input_image = input_image.resize(new_size, resampling)
        target_image = target_image.resize(new_size, resampling)

        max_start = max(0, resized_width - self.patch_width)
        if self.training:
            start = random.randint(0, max_start) if max_start > 0 else 0
        else:
            start = fixed_start
        start = max(0, min(int(start), max_start))

        crop_box = (start, 0, min(start + self.patch_width, resized_width), self.patch_height)
        input_crop = input_image.crop(crop_box)
        target_crop = target_image.crop(crop_box)

        if input_crop.width < self.patch_width:
            padded_input = Image.new("RGB", (self.patch_width, self.patch_height), (255, 255, 255))
            padded_target = Image.new("RGB", (self.patch_width, self.patch_height), (255, 255, 255))
            padded_input.paste(input_crop, (0, 0))
            padded_target.paste(target_crop, (0, 0))
            input_crop, target_crop = padded_input, padded_target

        return self._to_tensor(input_crop), self._to_tensor(target_crop)

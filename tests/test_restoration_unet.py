from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from models.handwriting_restoration_unet import HandwritingRestorationUNet
from training.restoration_dataset import (
    PairedLinePatchDataset,
    make_writer_balanced_sampler,
    writer_sample_weights,
)
from training.restoration_losses import restoration_loss, psnr_score, ssim_score


class RestorationUNetTests(unittest.TestCase):
    def test_model_preserves_patch_shape_and_range(self):
        model = HandwritingRestorationUNet(base_channels=8)
        x = torch.rand(2, 3, 128, 256)
        with torch.no_grad():
            y = model(x)
        self.assertEqual(tuple(y.shape), tuple(x.shape))
        self.assertGreaterEqual(float(y.min()), 0.0)
        self.assertLessEqual(float(y.max()), 1.0)

    def test_loss_and_metrics_are_finite(self):
        target = torch.rand(2, 3, 128, 256)
        prediction = (target + 0.03 * torch.randn_like(target)).clamp(0, 1)
        loss, l1, edge = restoration_loss(prediction, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(l1))
        self.assertTrue(torch.isfinite(edge))
        self.assertTrue(torch.isfinite(psnr_score(prediction, target)))
        self.assertTrue(torch.isfinite(ssim_score(prediction, target)))

    def test_writer_weights_equalize_total_writer_weight(self):
        writer_ids = ["A"] * 4 + ["B"] * 2 + ["C"]
        weights = writer_sample_weights(writer_ids)
        totals = {}
        for writer_id, weight in zip(writer_ids, weights.tolist()):
            totals[writer_id] = totals.get(writer_id, 0.0) + weight
        self.assertAlmostEqual(totals["A"], totals["B"], places=6)
        self.assertAlmostEqual(totals["B"], totals["C"], places=6)
        sampler = make_writer_balanced_sampler(writer_ids, seed=42)
        self.assertEqual(len(list(iter(sampler))), len(writer_ids))

    def test_dataset_tiles_aligned_pairs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "train" / "inputs").mkdir(parents=True)
            (root / "train" / "targets").mkdir(parents=True)
            input_img = Image.new("RGB", (800, 160), "white")
            draw = ImageDraw.Draw(input_img)
            draw.line((0, 80, 799, 80), fill=(150, 190, 210), width=2)
            target_img = Image.new("RGB", (800, 160), "white")
            draw_target = ImageDraw.Draw(target_img)
            draw_target.text((20, 60), "handwriting sample", fill=(20, 40, 80))
            input_img.save(root / "train" / "inputs" / "sample.png")
            target_img.save(root / "train" / "targets" / "sample.png")

            manifest = root / "manifest.csv"
            fields = ["sample_id", "split", "line_id", "writer_id", "input_path", "target_path"]
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow({
                    "sample_id": "sample_v00", "split": "train", "line_id": "line1",
                    "writer_id": "writer1", "input_path": "train/inputs/sample.png",
                    "target_path": "train/targets/sample.png",
                })

            dataset = PairedLinePatchDataset(
                manifest, root, "train", patch_height=128, patch_width=256, training=False,
                validation_stride=192,
            )
            self.assertGreater(len(dataset), 1)
            x, y = dataset[0]
            self.assertEqual(tuple(x.shape), (3, 128, 256))
            self.assertEqual(tuple(y.shape), (3, 128, 256))


if __name__ == "__main__":
    unittest.main()

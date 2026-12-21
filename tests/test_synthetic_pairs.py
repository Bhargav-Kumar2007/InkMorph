from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocessing.synthetic_pairs import extract_ink_alpha, generate_pair
from preprocessing.sampling import writer_balanced_sample, writer_count_summary


class SyntheticPairTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.source = Path(self.temp_dir.name) / "sample.png"
        self.template = Path(self.temp_dir.name) / "word_blue_ruled.png"
        template = Image.new("RGB", (900, 1400), (255, 255, 255))
        template_draw = ImageDraw.Draw(template)
        for y in range(60, 1400, 34):
            template_draw.line((0, y, 900, y), fill=(176, 201, 222), width=2)
        template_draw.line((75, 0, 75, 1400), fill=(218, 155, 160), width=2)
        template.save(self.template)
        image = Image.new("L", (360, 88), 250)
        draw = ImageDraw.Draw(image)
        draw.line((15, 60, 345, 60), fill=35, width=3)
        draw.line((35, 55, 75, 20, 105, 56, 145, 25, 185, 56), fill=25, width=3)
        draw.ellipse((210, 35, 230, 55), outline=30, width=3)
        image.save(self.source)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()


    def test_writer_balanced_pilot_selects_distinct_writers_first(self) -> None:
        rows = [
            {"writer_id": writer, "line_id": f"{writer}-{line}"}
            for writer in ["000", "001", "002", "003", "004", "005"]
            for line in range(4)
        ]
        selected = writer_balanced_sample(rows, 6, np.random.default_rng(42))
        self.assertEqual(len(selected), 6)
        self.assertEqual(len({row["writer_id"] for row in selected}), 6)

    def test_writer_balanced_sampling_remains_even_across_rounds(self) -> None:
        rows = [
            {"writer_id": writer, "line_id": f"{writer}-{line}"}
            for writer in ["000", "001", "002"]
            for line in range(8)
        ]
        selected = writer_balanced_sample(rows, 8, np.random.default_rng(7))
        stats = writer_count_summary(selected)
        self.assertEqual(stats["unique_writers"], 3)
        self.assertLessEqual(
            stats["max_samples_per_writer"] - stats["min_samples_per_writer"], 1
        )

    def test_writer_balanced_sampling_with_zero_limit_returns_all_rows(self) -> None:
        rows = [
            {"writer_id": writer, "line_id": f"{writer}-{line}"}
            for writer in ["000", "001"]
            for line in range(3)
        ]
        selected = writer_balanced_sample(rows, 0, np.random.default_rng(9))
        self.assertEqual(len(selected), len(rows))
        self.assertEqual({row["line_id"] for row in selected}, {row["line_id"] for row in rows})

    def test_ink_alpha_is_grayscale_and_nonempty(self) -> None:
        alpha = extract_ink_alpha(self.source)
        arr = np.asarray(alpha)
        self.assertEqual(arr.ndim, 2)
        self.assertGreater(np.count_nonzero(arr > 0), 20)

    def test_pair_dimensions_match_and_are_rgb(self) -> None:
        rng = np.random.default_rng(1234)
        input_image, target_image, metadata = generate_pair(self.source, rng)
        self.assertEqual(input_image.size, target_image.size)
        self.assertEqual(input_image.mode, "RGB")
        self.assertEqual(target_image.mode, "RGB")
        self.assertIn(metadata.pattern, {"blue_ruled", "grey_ruled", "red_margin", "graph", "dotted", "unruled"})

    def test_word_exported_template_path_is_supported(self) -> None:
        for seed in range(100):
            input_image, target_image, metadata = generate_pair(
                self.source, np.random.default_rng(seed), word_templates=[self.template]
            )
            if metadata.template_source != "built_in":
                self.assertEqual(metadata.template_source, self.template.name)
                self.assertEqual(input_image.size, target_image.size)
                self.assertGreater(np.mean(np.abs(np.asarray(input_image, dtype=np.int16) - np.asarray(target_image, dtype=np.int16))), 0.1)
                return
        self.fail("External Word template selection was not reached")

    def test_input_and_target_differ_for_a_ruled_seed(self) -> None:
        # Find a deterministic seed that selects a ruled pattern.
        for seed in range(100):
            input_image, target_image, metadata = generate_pair(self.source, np.random.default_rng(seed))
            if metadata.pattern != "unruled":
                self.assertGreater(np.mean(np.abs(np.asarray(input_image, dtype=np.int16) - np.asarray(target_image, dtype=np.int16))), 0.1)
                break
        else:
            self.fail("Could not generate a ruled sample in deterministic seed sweep")


if __name__ == "__main__":
    unittest.main(verbosity=2)

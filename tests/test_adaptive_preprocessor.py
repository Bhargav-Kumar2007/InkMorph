from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from preprocessing.adaptive_preprocessor import _estimate_skew, _safe_removal_mask, process_page
from preprocessing.page_analyzer import analyze_page


class AdaptivePreprocessorSmokeTest(unittest.TestCase):
    def test_ruled_page_preview_is_non_destructive(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            page = np.full((900, 700, 3), 245, dtype=np.uint8)
            for y in range(70, 880, 48):
                cv2.line(page, (25, y), (675, y), (195, 207, 218), 1, cv2.LINE_AA)
            cv2.line(page, (85, 30), (85, 880), (205, 175, 180), 2, cv2.LINE_AA)
            for y in range(120, 850, 96):
                cv2.putText(page, "Ballpoint handwriting", (110, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (45, 55, 105), 2, cv2.LINE_AA)
            source = root / "ruled_page.png"
            Image.fromarray(page).save(source)
            before = hashlib.sha256(source.read_bytes()).hexdigest()

            result = process_page(source, root / "processed")
            after = hashlib.sha256(source.read_bytes()).hexdigest()

            self.assertEqual(before, after, "The original source file must remain unchanged.")
            self.assertGreater(result["diagnostics"]["horizontal_rule_components"], 0)
            self.assertTrue(Path(result["output_paths"]["Detection overlay"]).exists())
            self.assertTrue(Path(result["output_paths"]["Ink protection mask"]).exists())
            self.assertTrue(Path(result["output_paths"]["Cleaned candidate"]).exists())
            self.assertTrue(Path(result["output_paths"]["Diagnostics"]).exists())

            stats = analyze_page(source)
            self.assertIn("blue_cyan_pixel_count", stats)
            self.assertIn("red_magenta_pixel_count", stats)


class HoughOutputShapeRegressionTest(unittest.TestCase):
    def test_estimate_skew_accepts_two_dimensional_hough_output(self) -> None:
        gray = np.full((500, 700), 245, dtype=np.uint8)
        lines_2d = np.array(
            [[20, 100, 650, 104], [20, 220, 650, 224], [20, 340, 650, 344]],
            dtype=np.int32,
        )
        with patch("cv2.HoughLinesP", return_value=lines_2d):
            angle, count = _estimate_skew(gray)
        self.assertEqual(count, 3)
        self.assertGreater(angle, 0.0)

    def test_estimate_skew_accepts_three_dimensional_hough_output(self) -> None:
        gray = np.full((500, 700), 245, dtype=np.uint8)
        lines_3d = np.array(
            [[20, 100, 650, 104], [20, 220, 650, 224], [20, 340, 650, 344]],
            dtype=np.int32,
        )[:, None, :]
        with patch("cv2.HoughLinesP", return_value=lines_3d):
            angle, count = _estimate_skew(gray)
        self.assertEqual(count, 3)
        self.assertGreater(angle, 0.0)


class AdaptiveMaskAndColorTest(unittest.TestCase):
    def _candidate_row(self):
        rgb = np.full((100, 240, 3), 245, dtype=np.uint8)
        gray = np.full((100, 240), 245, dtype=np.uint8)
        horizontal = np.zeros_like(gray)
        vertical = np.zeros_like(gray)
        horizontal[50, 10:230] = 255
        # Faint, low-chroma blue-grey notebook rule.
        rgb[50, 10:230] = (190, 198, 205)
        gray[50, 10:230] = cv2.cvtColor(rgb[50:51, 10:230], cv2.COLOR_RGB2GRAY)[0]
        return rgb, gray, horizontal, vertical

    def test_dark_pen_crossing_is_protected(self) -> None:
        rgb, gray, horizontal, vertical = self._candidate_row()
        rgb[50, 100:125] = (45, 65, 150)
        gray[50, 100:125] = cv2.cvtColor(rgb[50:51, 100:125], cv2.COLOR_RGB2GRAY)[0]
        removal, protection, info = _safe_removal_mask(rgb, gray, horizontal, vertical)
        self.assertGreater(cv2.countNonZero(removal), 100)
        self.assertEqual(cv2.countNonZero(removal[50, 100:125]), 0)
        self.assertGreater(cv2.countNonZero(protection[50, 100:125]), 0)
        self.assertIn("local_rule_colour_outlier_plus_luminance_q30", info["threshold_method"])

    def test_chromatic_pen_crossing_is_protected_even_when_similarly_bright(self) -> None:
        rgb, gray, horizontal, vertical = self._candidate_row()
        # Near-matched grayscale level to the rule, but visibly coloured. This tests
        # the colour-outlier route rather than only the dark-pixel protection.
        rgb[50, 100:125] = (255, 170, 190)
        gray[50, 100:125] = cv2.cvtColor(rgb[50:51, 100:125], cv2.COLOR_RGB2GRAY)[0]
        removal, protection, info = _safe_removal_mask(rgb, gray, horizontal, vertical)
        self.assertEqual(cv2.countNonZero(removal[50, 100:125]), 0)
        self.assertGreater(cv2.countNonZero(protection[50, 100:125]), 0)
        self.assertGreater(info["horizontal_protection"]["color_protected_pixels"], 0)

    def test_cleaned_candidate_keeps_rgb_color(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            page = np.full((600, 500, 3), 245, dtype=np.uint8)
            for y in range(70, 580, 42):
                cv2.line(page, (15, y), (485, y), (190, 205, 220), 1, cv2.LINE_AA)
            for y in range(120, 560, 84):
                cv2.putText(page, "Blue ink", (45, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (35, 55, 145), 2, cv2.LINE_AA)
            source = root / "blue_ink_page.png"
            Image.fromarray(page).save(source)

            result = process_page(source, root / "processed")
            cleaned = np.asarray(Image.open(result["output_paths"]["Cleaned candidate"]).convert("RGB"))

            self.assertEqual(cleaned.ndim, 3)
            self.assertEqual(cleaned.shape[2], 3)
            self.assertGreater(float(np.std(cleaned[:, :, 2].astype(np.float32) - cleaned[:, :, 0].astype(np.float32))), 1.0)
            self.assertTrue(result["diagnostics"]["cleaned_candidate_preserves_color"])


if __name__ == "__main__":
    unittest.main()

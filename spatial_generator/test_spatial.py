import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.style_encoder import WriterStyleEncoder
from spatial_generator.model import SpatialHandwritingGenerator, extract_spatial_style_tokens


class SpatialGeneratorTests(unittest.TestCase):
    def test_spatial_tokens_and_generator_gradients(self):
        style_enc = WriterStyleEncoder(num_writers=10, embedding_dim=256).eval()
        gen = SpatialHandwritingGenerator(vocab_size=96)

        support_images = torch.rand(2, 5, 1, 64, 512)
        support_widths = torch.tensor(
            [[320, 400, 250, 500, 310], [280, 350, 410, 200, 300]], dtype=torch.long
        )
        global_style, ref_tokens, ref_mask = extract_spatial_style_tokens(
            style_enc, support_images, support_widths
        )
        self.assertEqual(global_style.shape, (2, 256))
        self.assertEqual(ref_tokens.shape, (2, 5 * 4 * 32, 256))
        self.assertEqual(ref_mask.shape, (2, 5 * 4 * 32))

        tokens = torch.randint(1, 90, (2, 16))
        text_lengths = torch.tensor([16, 11], dtype=torch.long)
        target_widths = torch.tensor([300, 220], dtype=torch.long)

        out = gen(tokens, text_lengths, global_style, ref_tokens, ref_mask, target_widths)
        img = out["reconstruction"]
        self.assertEqual(img.shape, (2, 1, 64, 300))
        img.mean().backward()

        for name, p in gen.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"Missing grad for {name}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {name}")


if __name__ == "__main__":
    unittest.main()

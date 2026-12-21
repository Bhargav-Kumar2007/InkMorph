import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.generator_v3 import (
    StyleModulatedHandwritingGenerator,
    WriterPatchDiscriminator,
)


class GeneratorV3Tests(unittest.TestCase):
    def test_generator_and_discriminator_shapes_and_grads(self):
        gen = StyleModulatedHandwritingGenerator(vocab_size=96)
        disc = WriterPatchDiscriminator(style_dim=256)

        tokens = torch.randint(1, 90, (2, 18))
        text_lengths = torch.tensor([18, 12], dtype=torch.long)
        style = torch.randn(2, 256)
        target_widths = torch.tensor([320, 240], dtype=torch.long)
        z = torch.randn(2, 64)

        out = gen(tokens, text_lengths, style, target_widths, z=z)
        img = out["reconstruction"]
        self.assertEqual(img.shape, (2, 1, 64, 320))
        self.assertGreaterEqual(float(img.min()), 0.0)
        self.assertLessEqual(float(img.max()), 1.0)
        # Padded region of sample 2 (columns 240..320) must be white (1.0)
        self.assertTrue(torch.allclose(img[1, :, :, 240:], torch.ones_like(img[1, :, :, 240:])))

        d_out = disc(img, style, target_widths)
        self.assertEqual(d_out.shape, (2, 1))
        loss = -d_out.mean()
        loss.backward()

        for name, p in gen.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"Missing grad for {name}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {name}")


if __name__ == "__main__":
    unittest.main()

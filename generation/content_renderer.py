
from pathlib import Path
import math

import numpy as np
import torch

from PIL import Image, ImageDraw, ImageFont


HEIGHT = 64
FONT_SIZE = 44
PADDING = 12

WINDOWS_FONT_DIR = Path(r"C:\Windows\Fonts")


def load_content_font():

    candidates = [
        WINDOWS_FONT_DIR / "times.ttf",
        WINDOWS_FONT_DIR / "arial.ttf",
        WINDOWS_FONT_DIR / "segoeui.ttf"
    ]

    for path in candidates:

        if path.exists():

            return ImageFont.truetype(
                str(path),
                FONT_SIZE
            )

    raise FileNotFoundError(
        "No supported font found."
    )


FONT = load_content_font()


def render_text_line(text):

    if not isinstance(text, str) or not text.strip():

        raise ValueError("Text cannot be empty")

    probe = Image.new(
        "L",
        (1, HEIGHT),
        255
    )

    draw = ImageDraw.Draw(probe)

    bbox = draw.textbbox(
        (0, 0),
        text,
        font=FONT
    )

    text_width = max(1, bbox[2] - bbox[0])

    text_height = max(1, bbox[3] - bbox[1])

    canvas_width = text_width + 2 * PADDING

    # Keep original glyph proportions.
    # Never stretch to match handwritten target width.

    canvas = Image.new(
        "L",
        (canvas_width, HEIGHT),
        255
    )

    draw = ImageDraw.Draw(canvas)

    x = PADDING - bbox[0]

    y = (
        HEIGHT - text_height
    ) // 2 - bbox[1]

    draw.text(
        (x, y),
        text,
        font=FONT,
        fill=0
    )

    image = np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        image.copy()
    ).unsqueeze(0)

    return tensor, canvas_width


def render_content_batch(texts):

    images = []
    content_widths = []

    for text in texts:

        image, width = render_text_line(text)

        images.append(image)

        content_widths.append(width)

    max_width = max(content_widths)

    padded_width = (
        math.ceil(max_width / 16) * 16
    )

    batch = torch.ones(
        len(images),
        1,
        HEIGHT,
        padded_width,
        dtype=torch.float32
    )

    for i, image in enumerate(images):

        width = image.shape[-1]

        batch[
            i, :, :, :width
        ] = image

    return (
        batch,
        torch.tensor(
            content_widths,
            dtype=torch.long
        )
    )

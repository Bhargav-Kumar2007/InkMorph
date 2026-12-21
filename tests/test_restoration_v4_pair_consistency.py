"""Quick consistency test for v4.1 shared camera transforms."""
from __future__ import annotations

import numpy as np
from PIL import Image

from preprocessing.synthetic_pairs_v4 import (
    _capture_parameters,
    _build_shared_capture_fields,
    _apply_camera_capture,
)


def main() -> None:
    rng = np.random.default_rng(20261220)
    image_array = rng.integers(180, 250, size=(160, 520, 3), dtype=np.uint8)
    image = Image.fromarray(image_array, mode="RGB")
    params = _capture_parameters(rng)
    fields = _build_shared_capture_fields(image.width, image.height, params, rng)

    # If the base input and target are identical, the captured pair must also
    # be pixel-identical. This catches independently sampled illumination,
    # shadow, texture, noise, affine, blur, or JPEG processing.
    a = _apply_camera_capture(image, params, fields)
    b = _apply_camera_capture(image.copy(), params, fields)
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    if not np.array_equal(a_arr, b_arr):
        raise AssertionError("Shared transform test failed: identical inputs diverged.")
    print("PASS: identical base images remain identical after paired camera capture.")
    print("Output dimensions:", a.size)
    print("Capture profile:", params["profile"])


if __name__ == "__main__":
    main()

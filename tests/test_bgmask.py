from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_mask_keeps_saffron_red_and_greys_out_white_and_dark():
    import saffron_cnn_gnn as sg

    pixels = np.array([[[[200, 30, 10], [250, 250, 250], [20, 5, 5], [30, 120, 200]]]], dtype="float32")
    mask = sg.saffron_pixel_mask(pixels).numpy()[0, 0, :, 0]
    assert mask.tolist() == [1.0, 0.0, 0.0, 0.0]
    masked = sg.mask_background(pixels).numpy()[0, 0]
    assert masked[0].tolist() == [200, 30, 10]
    assert np.allclose(masked[1:], 127.5)

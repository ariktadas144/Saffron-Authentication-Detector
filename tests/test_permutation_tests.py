from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_separating_scores_beat_chance_and_identical_methods_do_not_differ():
    from scripts.permutation_tests import run_tests

    y = np.array([0] * 10 + [1] * 10)
    perfect = y * 0.8 + 0.1
    samples = pd.DataFrame({"y": y, "camera": "A", "proposed_calibrated": perfect,
                            "colour_calibrated": perfect, "exif_calibrated": np.linspace(0, 1, 20)[::-1]})
    t = run_tests(samples, n=999, seed=0).query("scope == 'all samples'").set_index(["test", "versus", "method"])
    assert t.loc[("label", "chance", "proposed"), "p_value"] == 1 / 1000
    assert t.loc[("label", "chance", "exif"), "p_value"] > 0.5
    assert t.loc[("paired", "colour", "proposed"), "observed"] == 0
    assert t.loc[("paired", "colour", "proposed"), "p_value"] == 1.0
    assert t.loc[("paired", "exif", "proposed"), "p_value"] < 0.01

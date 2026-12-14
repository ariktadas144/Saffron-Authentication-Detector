from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def test_confusion_figure_counts_match_threshold_and_files_are_written(tmp_path):
    from scripts.make_figures import fig_confusion, style

    style()
    samples = pd.DataFrame({"y": [0, 0, 0, 1, 1], "proposed_calibrated": [0.1, 0.2, 0.7, 0.9, 0.4],
                            "colour_calibrated": [0.1] * 5, "exif_calibrated": [0.9] * 5})
    fig_confusion(samples, "toy", tmp_path)
    counts = pd.read_csv(tmp_path / "confusion_matrices.csv").set_index(["method", "true", "predicted"])["count"]
    assert counts[("Proposed", "real", "fake")] == 1 and counts[("Proposed", "fake", "real")] == 1
    assert counts[("Colour baseline", "fake", "real")] == 2 and counts[("EXIF-only baseline", "real", "fake")] == 3
    assert all((tmp_path / f"confusion_matrices.{ext}").is_file() for ext in ("png", "pdf"))

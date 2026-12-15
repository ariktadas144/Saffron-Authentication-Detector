"""Regression checks for group-level development figures."""
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.make_journal_figures import development_scores


def test_validation_group_means_and_saved_cutoff(tmp_path):
    folder = tmp_path / "cnn"
    folder.mkdir()
    col = "single view, cnn"
    data = pd.DataFrame(dict(path=["a", "b", "c"], group=["g", "g", "h"],
                             source=["original"]*3, y=[0, 0, 1]))
    data[col] = [.4, .8, .75]
    (folder / "sample_thresholds.json").write_text(json.dumps({col: .7}))
    data.to_csv(folder / "preds_val.csv", index=False)
    table, scores, _ = development_scores(tmp_path, ["cnn"])
    assert table.loc["CNN", "groups"] == 2
    assert table.loc["CNN", "Accuracy"] == 1
    assert scores.loc["g", "CNN"] == pytest.approx(.6)
    data.loc[0, "y"] = 1
    data.to_csv(folder / "preds_val.csv", index=False)
    with pytest.raises(ValueError, match="group labels"):
        development_scores(tmp_path, ["cnn"])

"""Training-only image figure checks."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.make_journal_figures import training_scores


def test_training_images_count_separately(tmp_path):
    folder = tmp_path / "training_image_analysis"
    folder.mkdir()
    path = folder / "cnn_training_images.csv"
    df = pd.DataFrame(dict(path=["a", "b", "c"], group=["g","g","h"],
                           source="original", split="train", y=[0,0,1], p_fake=[.1,.6,.5]))
    df.to_csv(path,index=False)
    table, scores, _ = training_scores(tmp_path, ["cnn"])
    assert len(scores) == table.loc["CNN","images"] == 3
    assert table.loc["CNN","Accuracy"] == pytest.approx(2/3)
    for split in ["val","test"]:
        df.assign(split=split).to_csv(path,index=False)
        with pytest.raises(ValueError):
            training_scores(tmp_path, ["cnn"])
    df.assign(path=["a","a","c"]).to_csv(path,index=False)
    with pytest.raises(ValueError):
        training_scores(tmp_path, ["cnn"])

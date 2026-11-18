from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _originals(n: int = 30) -> pd.DataFrame:
    return pd.DataFrame([{"region": r, "stem": f"img{i}"} for r in ("MEKNES", "AZILAL", "TALIOUINE") for i in range(n)])


def test_lookalike_pairs_share_a_group_and_never_straddle_the_holdout():
    from scripts.make_sdb_manifests import assign_groups, split_holdout

    frame = _originals()
    pairs = pd.DataFrame({"a": ["TALIOUINE/img1", "TALIOUINE/img2"], "b": ["TALIOUINE/img2", "TALIOUINE/img3"]})
    frame["group"] = assign_groups(frame, pairs)
    linked = frame[(frame.region == "TALIOUINE") & frame.stem.isin(["img1", "img2", "img3"])]
    assert linked.group.nunique() == 1 and frame.group.nunique() == len(frame) - 2

    held = split_holdout(frame, seed=42)
    assert not set(frame.group[held]) & set(frame.group[~held])
    assert 0.15 < held.mean() < 0.25
    assert set(frame.region[held]) == {"MEKNES", "AZILAL", "TALIOUINE"}


def test_region_holdout_takes_the_whole_region_and_nothing_else():
    from scripts.make_sdb_manifests import assign_groups, holdout_mask

    frame = _originals()
    frame["group"] = assign_groups(frame, pd.DataFrame({"a": [], "b": []}))
    held = holdout_mask(frame, seed=42, region="TALIOUINE")
    assert held.sum() == 30 and set(frame.region[held]) == {"TALIOUINE"}
    assert not set(frame.group[held]) & set(frame.group[~held])
    assert holdout_mask(frame, seed=42).equals(holdout_mask(frame, seed=42, region=None))


def test_train_only_fold_never_reaches_validation_or_test():
    from scripts.make_sdb_manifests import TRAIN_ONLY_FOLD

    folds = pd.Series([0, 1, 2, 3, 4, TRAIN_ONLY_FOLD, TRAIN_ONLY_FOLD])
    n_folds = int(folds.max()) + 1  # how run_cv.py and train_fold.py count folds
    assert n_folds == 5
    for k in range(n_folds):
        kv = (k + 1) % n_folds
        train = ~folds.isin([k, kv])  # the selection rule in run_fold()
        assert train[folds == TRAIN_ONLY_FOLD].all()
        assert not (folds[folds.isin([k, kv])] == TRAIN_ONLY_FOLD).any()


def test_false_alarm_rows_count_genuine_images_called_fake():
    from scripts.score_external import false_alarm_rows
    from wombat_beam import aggregate_by_group

    probs = {"m": np.array([0.9, 0.9, 0.1, 0.6])}
    groups = np.array(["a", "a", "b", "c"])
    rows = false_alarm_rows(probs, groups, {"m": 0.5}, {"m": 0.7}, aggregate_by_group)
    image, sample = rows
    assert (image["level"], image["n"], image["false_alarms"], image["false_alarm_rate"]) == ("image", 4, 3, 0.75)
    assert (sample["level"], sample["n"], sample["false_alarms"]) == ("sample", 3, 1)  # only group a is >= 0.7

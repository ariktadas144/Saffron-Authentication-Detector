"""Tests for the restructured journal split and standalone CNN / GNN / Full architectures."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _mock_orig_and_sdb():
    # Original: 31 real groups (total 171 images), 28 fake groups of 5 (140 images)
    orig_rows = []
    real_sizes = [6] * 16 + [5] * 15  # sum = 96 + 75 = 171
    for gi, sz in enumerate(real_sizes):
        for s in range(sz):
            orig_rows.append({
                "path": f"data/images/real/R{gi}_{s}.jpg", "label": 0, "cls": "real",
                "type": np.nan, "sample": f"R{gi}", "shot": s + 1,
                "orig_split": "train", "group": f"R{gi}", "fold": 0,
                "orig_path": f"data/images/real/R{gi}_{s}.jpg",
            })
    for gi in range(28):
        for s in range(5):
            orig_rows.append({
                "path": f"data/images/fake/F{gi}_{s}.jpg", "label": 1, "cls": "fake",
                "type": "C", "sample": f"F{gi}", "shot": s + 1,
                "orig_split": "train", "group": f"F{gi}", "fold": 0,
                "orig_path": f"data/images/fake/F{gi}_{s}.jpg",
            })

    # Saffron-DB: 303 singletons + 3 pairs + 1 group of 9 = 318 images (307 groups)
    sdb_rows = []
    regions = ["MEKNES", "AZILAL", "TALIOUINE"]
    sizes = [1] * 303 + [2] * 3 + [9]
    for gi, sz in enumerate(sizes):
        reg = regions[gi % 3]
        for s in range(sz):
            sdb_rows.append({
                "path": f"external_data/saffron_db_768/{reg}/img_{gi}_{s}.jpg",
                "label": 0, "cls": "real", "type": np.nan, "sample": f"img_{gi}_{s}",
                "shot": 1, "orig_split": f"saffron_db_{reg.lower()}",
                "group": f"SDB{gi:03d}", "fold": 0,
                "orig_path": f"external_data/saffron_db_768/{reg}/img_{gi}_{s}.jpg",
            })
    return pd.DataFrame(orig_rows), pd.DataFrame(sdb_rows)


def test_journal_split_exact_counts_and_no_group_leakage():
    from scripts.make_journal_split import ROLES, build_journal_split_manifest

    ours, sdb = _mock_orig_and_sdb()
    combined = build_journal_split_manifest(ours, sdb, seed=42, val_frac=0.2)

    assert len(combined) == 311 + 318
    assert combined.groupby("group")["fold"].nunique().max() == 1

    tv = combined[combined["fold"].isin([ROLES["train"], ROLES["val"]])]
    te = combined[combined["fold"] == ROLES["test"]]

    assert ((tv["source"] == "original") & (tv["label"] == 0)).sum() == 171
    assert ((tv["source"] == "saffron_db") & (tv["label"] == 0)).sum() == 200
    assert ((tv["source"] == "original") & (tv["label"] == 1)).sum() == 120

    assert ((te["source"] == "saffron_db") & (te["label"] == 0)).sum() == 118
    assert ((te["source"] == "original") & (te["label"] == 1)).sum() == 20
    assert ((te["source"] == "original") & (te["label"] == 0)).sum() == 0

    for role_code in ROLES.values():
        assert combined[combined["fold"] == role_code]["label"].nunique() == 2


def test_single_head_decoder_works_for_cnn_and_gnn():
    import wombat_beam as wb

    val = wb.Cache.synthetic(N=60, V=4, H=1, seed=1)
    test = wb.Cache.synthetic(N=30, V=4, H=1, seed=2)
    val.head_names = ["cnn"]
    test.head_names = ["cnn"]
    table, info = wb.evaluate_all(val, test, pop=6, iters=3, seed=0)
    assert "single view, cnn" in table.index
    assert "TTA mean-logit, cnn" in table.index
    assert "PROPOSED: Wombat-OA + weighted beam + log-prob fusion" in info["sample_table"].index


def test_standalone_cnn_and_gnn_tf_models():
    tf = pytest.importorskip("tensorflow")
    import saffron_cnn_gnn as sg

    x = np.random.default_rng(0).uniform(0, 255, (2, 128, 128, 3)).astype("float32")
    for arch, expected_head in (("cnn", "cnn"), ("gnn", "gnn")):
        cfg = sg.Config(img_size=128, imagenet=False, arch=arch)
        M = sg.build_models(cfg)
        out = M["model"](x, training=False)
        assert list(out.keys()) == [expected_head]
        assert out[expected_head].shape == (2, 1)
        if arch == "gnn":
            fmap = M["base"](tf.convert_to_tensor(x), training=False)
            h, w, c = fmap.shape[1:]
            g = tf.reshape(fmap, (2, h * w, c))
            att = M["model"].get_layer("gat_0").compute_attention(g).numpy()
            assert att.shape == (2, h * w, h * w, cfg.gnn_heads)
            assert np.allclose(att.sum(axis=2), 1.0, atol=1e-4)
        tf.keras.backend.clear_session()

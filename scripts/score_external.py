"""False-alarm rate of SAVED fold models on an external all-genuine image set (no retraining, no retuning).

    python scripts/score_external.py --run runs/cv_imagenet_v1 --manifest external_data/manifests/manifest_sdb_holdout.csv

Each fold's model scores every image; the fold's own fusion parameters and validation-tuned thresholds are
reused unchanged. Every external image is genuine (label 0), so false-alarm rate = fraction called fake.
Outputs in <run>/<name>/: false_alarm_by_fold.csv, false_alarm_summary.csv, probs_fold<k>.csv.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from manifest_paths import normalize_manifest_paths

PROPOSED = "PROPOSED: Wombat-OA + weighted beam + log-prob fusion"


def false_alarm_rows(probs: dict[str, np.ndarray], groups: np.ndarray, image_thr: dict, sample_thr: dict,
                     aggregate) -> list[dict]:
    """Image- and sample-level false-alarm rate per method for an all-genuine set (uses p >= threshold = fake)."""
    y = np.zeros(len(groups), dtype=int)
    rows = []
    for method, p in probs.items():
        sample_p, _ = aggregate(p, y, groups)
        for level, values, thr in (("image", p, image_thr[method]), ("sample", sample_p, sample_thr[method])):
            rows.append({"method": method, "level": level, "n": len(values), "threshold": thr,
                         "false_alarms": int((values >= thr).sum()),
                         "false_alarm_rate": float((values >= thr).mean())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", default="external_sdb_holdout")
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    import tensorflow as tf
    import saffron_cnn_gnn as sg
    import wombat_beam as wb

    ext = normalize_manifest_paths(pd.read_csv(a.manifest))
    if ext.label.any():
        raise SystemExit("external manifest must contain genuine (label 0) images only")
    out = os.path.join(a.run, a.name)
    os.makedirs(out, exist_ok=False)  # never overwrite earlier results
    folds = a.folds if a.folds is not None else sorted(
        int(d[4:]) for d in os.listdir(a.run) if d.startswith("fold") and d[4:].isdigit())
    rows = []
    for k in folds:
        fd = os.path.join(a.run, f"fold{k}")
        raw = json.load(open(os.path.join(fd, "config.json")))
        cfg = sg.Config(**{f.name: raw[f.name] for f in dataclasses.fields(sg.Config) if f.name in raw})
        cfg.imagenet = False  # weights come from the file
        models = sg.build_models(cfg)
        models["model"].load_weights(os.path.join(fd, "final.weights.h5"))
        ds = tf.data.Dataset.from_tensor_slices((ext.path.to_numpy(str), ext.label.to_numpy("float32")))
        ds = ds.map(lambda p, l: (sg._load_image(p, cfg.img_size, False), l[None])).batch(a.batch)
        cache = sg.extract_cache(models, ds, cfg, groups=ext.group.values, paths=ext.path.values)
        params = json.load(open(os.path.join(fd, "wombat_params.json")))
        params = {**params, "a": np.array(params["a"]), "tau": np.array(params["tau"]),
                  "beam": int(params["beam"]), "depth": int(params["depth"])}
        probs = {f"single view, {h}": wb.b_single(cache, h) for h in cache.head_names}
        probs[PROPOSED] = wb.decode(cache, params)
        fold_rows = false_alarm_rows(
            probs, cache.groups, json.load(open(os.path.join(fd, "thresholds.json"))),
            json.load(open(os.path.join(fd, "sample_thresholds.json"))), wb.aggregate_by_group)
        rows += [{"fold": k, **r} for r in fold_rows]
        pd.DataFrame({"path": ext.path, "group": ext.group, **probs}).to_csv(
            os.path.join(out, f"probs_fold{k}.csv"), index=False)
        print(f"fold {k}: " + ", ".join(
            f"{r['method'].split(':')[0]} {r['level']} {r['false_alarm_rate']:.3f}" for r in fold_rows))
        tf.keras.backend.clear_session()

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "false_alarm_by_fold.csv"), index=False)
    # ddof=0, the same std as run_cv.py summaries, so the paper uses one definition
    summary = table.groupby(["method", "level"], sort=False).false_alarm_rate.agg(
        mean="mean", std=lambda s: s.std(ddof=0), min="min", max="max")
    summary.to_csv(os.path.join(out, "false_alarm_summary.csv"))
    print(f"\nfalse-alarm rate on {len(ext)} genuine images / {ext.group.nunique()} groups, "
          f"mean and std over {len(folds)} fold models:\n{summary.round(4).to_string()}")


if __name__ == "__main__":
    main()

"""How much of each test image the background mask keeps, by class, before any model is scored on it.

    python scripts/bgmask_coverage.py --out-dir runs/bgmask_check_v1

If fake and real images keep very different fractions, the masked images leak the label through the mask
itself and the background-masked stress test cannot be interpreted. Also writes side-by-side previews
(original | masked) of a few images for a person to check that the mask keeps the threads.
"""
import _path  # noqa
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

import saffron_cnn_gnn as sg
from manifest_paths import normalize_manifest_paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--previews", type=int, default=4, help="per class")
    a = ap.parse_args()
    out = Path(a.out_dir)
    if out.exists():
        raise SystemExit(f"{out} exists: write each version to a new folder")
    man = normalize_manifest_paths(pd.read_csv(a.manifest))
    rows = []
    for path, label, group in zip(man.path, man.label, man.group):
        x = sg._load_image(path, a.img_size, False)[None]
        rows.append({"path": path, "group": group, "label": int(label),
                     "kept_fraction": float(tf.reduce_mean(sg.saffron_pixel_mask(x)))})
    table = pd.DataFrame(rows)
    out.mkdir(parents=True)
    table.to_csv(out / "coverage_by_image.csv", index=False)
    samples = table.groupby(["group", "label"], as_index=False).kept_fraction.mean()
    summary = samples.groupby("label").kept_fraction.describe()
    summary.index = summary.index.map({0: "real", 1: "fake"})
    summary.to_csv(out / "coverage_summary_by_sample.csv")
    print(summary.to_string())

    rng = np.random.default_rng(42)
    for label, name in ((0, "real"), (1, "fake")):
        groups = samples[samples.label == label].group.to_numpy()
        for g in rng.choice(groups, size=min(a.previews, len(groups)), replace=False):
            path = table[table.group == g].path.iloc[0]
            x = sg._load_image(path, a.img_size, False)[None]
            pair = tf.concat([x, sg.mask_background(x)], axis=2)[0]
            tf.io.write_file(str(out / f"preview_{name}_{g}.png"),
                             tf.io.encode_png(tf.cast(tf.round(pair), tf.uint8)))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

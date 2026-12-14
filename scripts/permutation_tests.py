"""Permutation tests on saved out-of-fold sample predictions (no retraining).

    python scripts/permutation_tests.py --run runs/cv_imagenet_v1 --run runs/cv_sdb_trainonly_v1 \
        --out-dir runs/permutation_v1

For each run and scope (all samples, each camera) it writes two tests to permutation_tests.csv:
- label: shuffle the fake/real labels across samples; is the method's AUC above chance?
- paired: swap the two methods' scores per sample at random; is the proposed model's AUC different from
  the baseline's (two-sided)?
p = (1 + #null at least as extreme) / (1 + n_permutations). The tests are conditional on the trained
models: they do not include training variance (seeds), which the seed repeats cover.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

BASELINES = ("colour", "exif")


def label_test(y: np.ndarray, p: np.ndarray, n: int, rng: np.random.Generator) -> tuple[float, float]:
    observed = roc_auc_score(y, p)
    null = np.array([roc_auc_score(rng.permutation(y), p) for _ in range(n)])
    return observed, (1 + np.count_nonzero(null >= observed)) / (n + 1)


def paired_test(y: np.ndarray, a: np.ndarray, b: np.ndarray, n: int,
                rng: np.random.Generator) -> tuple[float, float]:
    observed = roc_auc_score(y, a) - roc_auc_score(y, b)
    null = np.empty(n)
    for i in range(n):
        swap = rng.random(len(y)) < 0.5
        null[i] = roc_auc_score(y, np.where(swap, b, a)) - roc_auc_score(y, np.where(swap, a, b))
    return observed, (1 + np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12)) / (n + 1)


def run_tests(samples: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    scopes = [("all samples", samples)] + [(f"camera={c}", s) for c, s in samples.groupby("camera")]
    rows = []
    for scope, s in scopes:
        y = s.y.to_numpy(int)
        base = {"scope": scope, "n_samples": len(s), "n_fake": int(y.sum()), "n_real": int((1 - y).sum())}
        if len(np.unique(y)) < 2:
            continue
        rng = np.random.default_rng(seed)
        for key in ("proposed",) + BASELINES:
            if f"{key}_calibrated" in s:
                auc, p = label_test(y, s[f"{key}_calibrated"].to_numpy(float), n, rng)
                rows.append({**base, "test": "label", "method": key, "versus": "chance",
                             "observed": auc, "p_value": p})
        for key in BASELINES:
            if f"{key}_calibrated" in s:
                d, p = paired_test(y, s.proposed_calibrated.to_numpy(float),
                                   s[f"{key}_calibrated"].to_numpy(float), n, rng)
                rows.append({**base, "test": "paired", "method": "proposed", "versus": key,
                             "observed": d, "p_value": p})
    return pd.DataFrame(rows)


def main() -> None:
    from scripts.matched_subset_eval import load_oof, sample_predictions

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--audit", default="data/audit_exif.csv")
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out_dir)
    if out.exists():
        raise SystemExit(f"{out} exists: write each version to a new folder")
    tables = []
    for run in map(Path, a.run):
        samples = sample_predictions(load_oof(run, Path(a.manifest), Path(a.audit)))
        tables.append(run_tests(samples, a.permutations, a.seed).assign(run=run.name))
    table = pd.concat(tables, ignore_index=True)
    out.mkdir(parents=True)
    table.to_csv(out / "permutation_tests.csv", index=False)
    print(table.to_string(index=False))
    print(f"wrote {out / 'permutation_tests.csv'}")


if __name__ == "__main__":
    main()

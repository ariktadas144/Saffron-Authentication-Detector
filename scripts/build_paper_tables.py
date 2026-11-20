"""Build the paper's results tables from finished CV runs, pooling folds and seeds.

    python scripts/build_paper_tables.py \
        --setup ours_only=runs/cv_imagenet_v1 \
        --setup sdb_trainonly=runs/cv_sdb_trainonly_v1 \
        --setup sdb_loro_taliouine=runs/cv_sdb_loro_taliouine_v1 \
        --out-dir paper/tables/v1

A setup may list several runs (one per seed): --setup ours_only=runs/a,runs/a_s7,runs/a_s123.
Mean and std (ddof=0, as in run_cv.py) are taken over every (run, fold) pair. Before anything is written,
each run's own fold mean and std are compared with its summary_*.csv, so a table can only contain numbers
that the run itself reported. Values are written unrounded.

Outputs in --out-dir: results_sample.csv, results_image.csv, false_alarm.csv, pooled_ci.csv,
matched_subset.csv and provenance.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

PROPOSED = "PROPOSED: Wombat-OA + weighted beam + log-prob fusion"
METHODS = (
    PROPOSED,
    "single view, hafm",
    "colour-statistics random forest (baseline)",
    "exposure iso flash random forest (shortcut)",
    "size file bpp random forest (shortcut)",
)
METRICS = ("auc", "recall_fake", "specificity", "acc", "bal_acc")
LEVELS = {"sample": "ablation_sample_level.csv", "image": "ablation_test.csv"}


def parse_setups(values: list[str]) -> dict[str, list[Path]]:
    setups = {}
    for value in values:
        name, _, runs = value.partition("=")
        if not name or not runs:
            raise SystemExit(f"--setup must be NAME=RUN[,RUN...], got {value!r}")
        setups[name] = [Path(r) for r in runs.split(",")]
    return setups


def fold_table(run: Path, level: str) -> pd.DataFrame:
    """One row per (fold, method) with the fold's test metrics."""
    n_folds = json.loads((run / "cv_run.json").read_text(encoding="utf-8"))["fold_count"]
    frames = []
    for k in range(n_folds):
        table = pd.read_csv(run / f"fold{k}" / LEVELS[level], index_col=0)
        frames.append(table.loc[list(METHODS), list(METRICS)].assign(fold=k).rename_axis("method").reset_index())
    return pd.concat(frames, ignore_index=True)


def check_against_summary(run: Path, level: str, folds: pd.DataFrame) -> None:
    """Fail unless the fold table reproduces the run's own summary_<level>.csv (3-decimal display)."""
    summary = pd.read_csv(run / f"summary_{level}.csv", index_col=0)
    grouped = folds.groupby("method")[list(METRICS)]
    mean, std = grouped.mean(), grouped.std(ddof=0)
    for method in METHODS:
        for metric in METRICS:
            if metric not in summary.columns:
                continue
            ours = f"{round(mean.loc[method, metric], 3)} ± {round(std.loc[method, metric], 3)}"
            if summary.loc[method, metric] != ours:
                raise SystemExit(f"{run} {level} {method} {metric}: summary {summary.loc[method, metric]!r}, "
                                 f"recomputed {ours!r}")


def results(setups: dict[str, list[Path]], level: str) -> pd.DataFrame:
    rows = []
    for name, runs in setups.items():
        folds = []
        for run in runs:
            table = fold_table(run, level)
            check_against_summary(run, level, table)
            folds.append(table.assign(run=run.name))
        folds = pd.concat(folds, ignore_index=True)
        for method, part in folds.groupby("method", sort=False):
            row = {"setup": name, "method": method, "n_runs": part.run.nunique(), "n_values": len(part)}
            for metric in METRICS:
                row[f"{metric}_mean"] = part[metric].mean()
                row[f"{metric}_std"] = part[metric].std(ddof=0)
            rows.append(row)
    return pd.DataFrame(rows)


def false_alarms(setups: dict[str, list[Path]], external: str) -> pd.DataFrame:
    rows = []
    for name, runs in setups.items():
        tables = [pd.read_csv(run / external / "false_alarm_by_fold.csv").assign(run=run.name)
                  for run in runs if (run / external / "false_alarm_by_fold.csv").is_file()]
        if not tables:
            continue
        table = pd.concat(tables, ignore_index=True)
        for (method, level), part in table.groupby(["method", "level"], sort=False):
            rows.append({"setup": name, "method": method, "level": level, "n_runs": part.run.nunique(),
                         "n_values": len(part), "n_images_or_samples": int(part.n.iloc[0]),
                         "false_alarms_total": int(part.false_alarms.sum()),
                         "rate_mean": part.false_alarm_rate.mean(), "rate_std": part.false_alarm_rate.std(ddof=0),
                         "rate_max": part.false_alarm_rate.max()})
    return pd.DataFrame(rows)


def pooled_ci(setups: dict[str, list[Path]]) -> pd.DataFrame:
    """Per run: pooled out-of-fold point value and group-bootstrap 95% CI, sample level."""
    rows = []
    for name, runs in setups.items():
        for run in runs:
            point = pd.read_csv(run / "pooled_oof_sample_level.csv", index_col=0)
            ci = pd.read_csv(run / "pooled_oof_sample_ci.csv").set_index(["method", "metric"])
            for method in METHODS:
                for metric in METRICS:
                    rows.append({"setup": name, "run": run.name, "method": method, "metric": metric,
                                 "pooled": point.loc[method, metric],
                                 "lower_95": ci.loc[(method, metric), "lower_95"],
                                 "upper_95": ci.loc[(method, metric), "upper_95"]})
    return pd.DataFrame(rows)


def matched(setups: dict[str, list[Path]], manifest: Path, audit: Path) -> pd.DataFrame:
    from scripts.matched_subset_eval import evaluate_subsets, load_oof, sample_predictions

    frames = []
    for name, runs in setups.items():
        for run in runs:
            # Every setup tests on the project images only, so the project manifest describes the OOF rows.
            table = evaluate_subsets(sample_predictions(load_oof(run, manifest, audit)))
            frames.append(table.assign(setup=name, run=run.name))
    return pd.concat(frames, ignore_index=True)


def provenance(setups: dict[str, list[Path]]) -> pd.DataFrame:
    rows = []
    for name, runs in setups.items():
        for run in runs:
            config = json.loads((run / "cv_run.json").read_text(encoding="utf-8"))
            commit = run / "git_commit.txt"
            rows.append({"setup": name, "run": run.name, "manifest": config["manifest"], "seed": config["seed"],
                         "img_size": config["img_size"], "imagenet": config["imagenet"],
                         "capture_invariant": config.get("capture_invariant"),
                         "git_commit": commit.read_text(encoding="utf-8").strip() if commit.is_file()
                         else "not recorded in run folder"})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", action="append", required=True, help="NAME=RUN[,RUN...]")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--external", default="external_sdb_holdout", help="false-alarm folder inside each run")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--audit", default="data/audit_exif.csv")
    a = ap.parse_args()
    setups = parse_setups(a.setup)

    tables = {"results_sample.csv": results(setups, "sample"), "results_image.csv": results(setups, "image"),
              "false_alarm.csv": false_alarms(setups, a.external), "pooled_ci.csv": pooled_ci(setups),
              "matched_subset.csv": matched(setups, Path(a.manifest), Path(a.audit)),
              "provenance.csv": provenance(setups)}
    out = Path(a.out_dir)
    if out.exists():
        raise SystemExit(f"{out} exists: write each table version to a new folder")
    out.mkdir(parents=True)
    for file, table in tables.items():
        table.to_csv(out / file, index=False)
    shown = tables["results_sample.csv"]
    print(shown[["setup", "method", "n_runs", "auc_mean", "auc_std", "recall_fake_mean", "specificity_mean"]]
          .to_string(index=False))
    print(f"wrote {len(tables)} tables to {out}")


if __name__ == "__main__":
    main()

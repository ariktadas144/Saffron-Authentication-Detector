from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _fake_run(root: Path, aucs: list[float], summary_auc: str | None = None) -> Path:
    from scripts.build_paper_tables import LEVELS, METHODS, METRICS

    run = root / f"run{len(list(root.iterdir()))}"
    run.mkdir()
    (run / "cv_run.json").write_text(json.dumps({"fold_count": len(aucs)}), encoding="utf-8")
    for k, auc in enumerate(aucs):
        (run / f"fold{k}").mkdir()
        table = pd.DataFrame({m: [auc] * len(METHODS) for m in METRICS}, index=list(METHODS))
        for file in LEVELS.values():
            table.to_csv(run / f"fold{k}" / file)
    s = pd.Series(aucs)
    shown = summary_auc or f"{round(s.mean(), 3)} ± {round(s.std(ddof=0), 3)}"
    summary = pd.DataFrame({m: [shown] * len(METHODS) for m in METRICS}, index=list(METHODS))
    for level in LEVELS:
        summary.to_csv(run / f"summary_{level}.csv")
    return run


def test_results_pool_every_fold_of_every_seed(tmp_path):
    from scripts.build_paper_tables import PROPOSED, results

    a, b = _fake_run(tmp_path, [1.0, 0.8]), _fake_run(tmp_path, [0.6, 0.6])
    table = results({"setup": [a, b]}, "sample").set_index("method")
    assert table.loc[PROPOSED, "n_runs"] == 2 and table.loc[PROPOSED, "n_values"] == 4
    assert table.loc[PROPOSED, "auc_mean"] == pytest.approx(0.75)
    assert table.loc[PROPOSED, "auc_std"] == pytest.approx(pd.Series([1.0, 0.8, 0.6, 0.6]).std(ddof=0))


def test_results_refuse_numbers_the_run_summary_does_not_show(tmp_path):
    from scripts.build_paper_tables import results

    run = _fake_run(tmp_path, [1.0, 0.8], summary_auc="0.95 ± 0.05")
    with pytest.raises(SystemExit, match="summary"):
        results({"setup": [run]}, "sample")


def test_matched_subset_includes_colour_baseline_when_present():
    from scripts.matched_subset_eval import evaluate_subsets

    samples = pd.DataFrame({
        "group": ["a", "b", "c", "d"], "y": [0, 0, 1, 1], "camera": ["Samsung SM-G973F"] * 4,
        "flash_status": ["off"] * 4, "iso": [100, 125, 100, 160], "capture_date": ["2024-01-01"] * 4,
        "type": ["-", "-", "C", "C"], "n_images": [3] * 4,
        "proposed_calibrated": [0.1, 0.2, 0.8, 0.9], "colour_calibrated": [0.3, 0.6, 0.4, 0.9],
        "exif_calibrated": [0.2, 0.3, 0.7, 0.8],
    })
    result = evaluate_subsets(samples, n_bootstrap=20)
    matched = result[result.scope == "SM-G973F ISO 100/125/160, flash off"].set_index("method")
    assert set(matched.index) == {"Proposed", "Colour baseline", "EXIF-only baseline"}
    assert matched.loc["Colour baseline", "auc"] == pytest.approx(0.75)

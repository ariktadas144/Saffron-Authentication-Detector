"""Train and evaluate separate CNN (ConvNeXt-Tiny), GNN, and Full (ConvNeXt+GNN+HAFM+Wombat-OA)
models on the restructured Train / Validation / Test split.

Role encoding in manifest:
    fold = 0 -> locked test set (118 Saffron-DB real + 20 Original fake)
    fold = 1 -> validation set (20% of train+val pool, group-stratified)
    fold = 2 -> training set (remaining 80% of train+val pool)

Examples:
    # Fast local CPU smoke verification (not research results):
    python scripts/run_journal_experiment.py --smoke --out runs/smoke_journal_split

    # Full GPU run (Colab T4):
    python scripts/run_journal_experiment.py --out runs/journal_split_v1 --img-size 256
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import color_baseline as cb
import wombat_beam as wb
from audit_shortcuts import BASELINE_FEATURES, _classifier
from manifest_paths import normalize_manifest_paths

ARCHS = ("cnn", "gnn", "full")
ROLES = {"test": 0, "val": 1, "train": 2}
PROPOSED = "PROPOSED: Wombat-OA + weighted beam + log-prob fusion"


def _fit_shortcut_probs(
    audit: pd.DataFrame,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    feature_names: list[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    train = audit.iloc[tr_idx]
    val = audit.iloc[va_idx]
    test = audit.iloc[te_idx]
    model = _classifier(feature_names, audit)
    model.set_params(randomforestclassifier__random_state=seed)
    model.fit(train[feature_names], train["label"].astype(int))
    fake_col = list(model.classes_).index(1)
    return (
        model.predict_proba(val[feature_names])[:, fake_col],
        model.predict_proba(test[feature_names])[:, fake_col],
    )


def _check_cache_alignment(name: str, frame: pd.DataFrame, cache: wb.Cache) -> None:
    if (
        cache.paths is None
        or cache.groups is None
        or not np.array_equal(frame.path.astype(str).to_numpy(), cache.paths.astype(str))
        or not np.array_equal(frame.group.astype(str).to_numpy(), cache.groups.astype(str))
        or not np.array_equal(frame.label.to_numpy(), cache.y)
    ):
        raise ValueError(f"{name} cache does not match the manifest")


def _primary_method_for_arch(arch: str) -> str:
    if arch == "cnn":
        return "single view, cnn"
    if arch == "gnn":
        return "single view, gnn"
    return PROPOSED


def _save_split_predictions(
    frame: pd.DataFrame,
    audit_sub: pd.DataFrame,
    probs: dict[str, np.ndarray],
    out_csv: Path,
) -> None:
    df = pd.DataFrame({
        **probs,
        "path": frame["path"].to_numpy(),
        "group": frame["group"].to_numpy(),
        "y": frame["label"].to_numpy(),
        "source": frame["source"].to_numpy() if "source" in frame else "",
        "orig_split": frame["orig_split"].to_numpy() if "orig_split" in frame else "",
        "camera": audit_sub["camera"].to_numpy(),
        "flash_status": audit_sub["flash_status"].to_numpy(),
        "iso": audit_sub["iso"].to_numpy(),
        "capture_date": audit_sub["capture_date"].to_numpy(),
    })
    df.to_csv(out_csv, index=False)


def _evaluate_val_split(
    val_cache: wb.Cache,
    info: dict,
    extra_val_probs: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Compute validation-split image & sample metrics using the fitted parameters/thresholds."""
    val_probs: dict[str, np.ndarray] = {}
    for h in val_cache.head_names:
        val_probs[f"single view, {h}"] = wb.b_single(val_cache, h)
        val_probs[f"single view, {h} (validation-tuned threshold)"] = val_probs[f"single view, {h}"]
    val_probs["late fusion (prob avg), identity view"] = wb.b_late_fusion_identity(val_cache)
    primary_head = val_cache.head_names[-1]
    val_probs[f"TTA mean-logit, {primary_head}"] = wb.b_tta_mean_logit(val_cache, primary_head)
    val_probs[f"TTA mean-logit, {primary_head} (validation-tuned threshold)"] = val_probs[
        f"TTA mean-logit, {primary_head}"
    ]
    val_probs[f"TTA top-k confidence (old), {primary_head}"] = wb.b_tta_topk_conf(
        val_cache, primary_head
    )
    val_probs["log-prob fusion, equal weights, no beam"] = wb.b_logprob_fusion_no_beam(val_cache)
    pd0 = wb.unpack(wb.default_params(val_cache.shape[2], val_cache.shape[1]), val_cache.shape[2], val_cache.shape[1])
    val_probs["weighted beam + log-prob fusion (untuned)"] = wb.decode(val_cache, pd0)
    val_probs["weighted beam + log-prob fusion + random search"] = wb.decode(val_cache, info["params_random"])
    val_probs[PROPOSED] = wb.decode(val_cache, info["params"])
    val_probs.update(extra_val_probs)

    img_rows, smp_rows = {}, {}
    sample_groups = np.unique(val_cache.groups)
    for method, prob in val_probs.items():
        thr_img = info["thr"].get(method, 0.5)
        thr_smp = info["sample_thr"].get(method, 0.5)
        img_rows[method] = wb.metrics(val_cache.y, prob, thr_img)
        sp, sy = wb.aggregate_by_group(prob, val_cache.y, val_cache.groups)
        smp_rows[method] = wb.metrics(sy, sp, thr_smp)
    return pd.DataFrame(img_rows).T, pd.DataFrame(smp_rows).T, val_probs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="external_data/manifests/manifest_journal_split.csv")
    ap.add_argument("--audit", default="external_data/manifests/audit_journal_split.csv")
    ap.add_argument("--out", default="runs/journal_split_v1")
    ap.add_argument("--archs", nargs="+", choices=ARCHS, default=list(ARCHS))
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs-warm", type=int, default=3)
    ap.add_argument("--epochs-ft", type=int, default=25)
    ap.add_argument("--mc-samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pop", type=int, default=20)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--no-imagenet", action="store_true")
    ap.add_argument("--capture-invariant", action="store_true")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--evaluate-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="128 px, 1+1 epochs, random init (verification only)")
    a = ap.parse_args()

    if a.smoke:
        a.img_size = 128
        a.epochs_warm = 1
        a.epochs_ft = 1
        a.mc_samples = 4
        a.pop = 8
        a.iters = 4
        a.no_imagenet = True

    out = Path(a.out)
    out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    man_path = Path(a.manifest) if Path(a.manifest).is_absolute() else ROOT / a.manifest
    audit_path = Path(a.audit) if Path(a.audit).is_absolute() else ROOT / a.audit
    man = normalize_manifest_paths(pd.read_csv(man_path))
    audit = normalize_manifest_paths(pd.read_csv(audit_path), columns=("path",))
    if not audit[["path", "group"]].equals(man[["path", "group"]]):
        raise ValueError("Audit table is not row-aligned with manifest")
    audit["label"] = man["label"].to_numpy()

    run_meta = {
        "manifest": str(a.manifest),
        "audit": str(a.audit),
        "archs": list(a.archs),
        "img_size": a.img_size,
        "batch": a.batch,
        "epochs_warm": a.epochs_warm,
        "epochs_ft": a.epochs_ft,
        "mc_samples": a.mc_samples,
        "seed": a.seed,
        "imagenet": not a.no_imagenet,
        "capture_invariant": a.capture_invariant,
        "pop": a.pop,
        "iters": a.iters,
        "smoke": a.smoke,
    }
    meta_file = out / "experiment_config.json"
    if meta_file.exists() and not a.evaluate_only:
        prev = json.loads(meta_file.read_text(encoding="utf-8"))
        if prev != run_meta:
            raise ValueError(
                f"Existing {meta_file} has different settings; choose a new --out directory."
            )
    else:
        meta_file.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    # Compute colour and shortcut baselines once for the split
    tr_idx = man.index[man["fold"] == ROLES["train"]].to_numpy()
    va_idx = man.index[man["fold"] == ROLES["val"]].to_numpy()
    te_idx = man.index[man["fold"] == ROLES["test"]].to_numpy()
    tr_df = man.iloc[tr_idx].reset_index(drop=True)
    va_df = man.iloc[va_idx].reset_index(drop=True)
    te_df = man.iloc[te_idx].reset_index(drop=True)

    X_col = cb.features(man["path"].tolist(), cache=str(out / "colour_features.npz"))
    p_col_all = cb.fit_predict(
        X_col[tr_idx], tr_df["label"].to_numpy(), X_col[np.concatenate([va_idx, te_idx])], seed=a.seed
    )
    p_col_val, p_col_test = np.split(p_col_all, [len(va_idx)])

    extra_rows = {"colour-statistics random forest (baseline)": (p_col_test, 0.5)}
    extra_val_probs = {"colour-statistics random forest (baseline)": p_col_val}
    for feat_key in ("exposure_iso_flash", "size_file_bpp"):
        pv, pt = _fit_shortcut_probs(audit, tr_idx, va_idx, te_idx, BASELINE_FEATURES[feat_key], a.seed)
        label = f"{feat_key.replace('_', ' ')} random forest (shortcut)"
        extra_rows[label] = (pt, 0.5)
        extra_val_probs[label] = pv

    comp_image, comp_sample, comp_val_sample = [], [], []

    for arch in a.archs:
        arch_dir = out / arch
        arch_dir.mkdir(parents=True, exist_ok=True)
        cache_val_p = arch_dir / "cache_val.npz"
        cache_test_p = arch_dir / "cache_test.npz"

        if not a.evaluate_only and (a.retrain or not (cache_val_p.exists() and cache_test_p.exists())):
            cmd = [
                sys.executable,
                str(ROOT / "scripts" / "train_fold.py"),
                "--manifest", str(man_path),
                "--out", str(arch_dir),
                "--fold", "0",
                "--arch", arch,
                "--img-size", str(a.img_size),
                "--batch", str(a.batch),
                "--epochs-warm", str(a.epochs_warm),
                "--epochs-ft", str(a.epochs_ft),
                "--mc-samples", str(a.mc_samples),
                "--seed", str(a.seed),
            ]
            if a.no_imagenet:
                cmd.append("--no-imagenet")
            if a.capture_invariant:
                cmd.append("--capture-invariant")
            subprocess.run(cmd, check=True)

        val_cache = wb.Cache.load(str(cache_val_p))
        test_cache = wb.Cache.load(str(cache_test_p))
        _check_cache_alignment(f"{arch} val", va_df, val_cache)
        _check_cache_alignment(f"{arch} test", te_df, test_cache)

        table_img, info = wb.evaluate_all(
            val_cache, test_cache, pop=a.pop, iters=a.iters, seed=a.seed,
            extra_rows=extra_rows, extra_val_probs=extra_val_probs,
        )
        table_smp = info["sample_table"]
        val_img, val_smp, val_probs = _evaluate_val_split(val_cache, info, extra_val_probs)

        table_img.to_csv(arch_dir / "ablation_test.csv")
        table_smp.to_csv(arch_dir / "ablation_sample_level.csv")
        val_img.to_csv(arch_dir / "ablation_val_image.csv")
        val_smp.to_csv(arch_dir / "ablation_val_sample.csv")

        _save_split_predictions(va_df, audit.iloc[va_idx], val_probs, arch_dir / "preds_val.csv")
        _save_split_predictions(te_df, audit.iloc[te_idx], info["probs"], arch_dir / "preds_test.csv")

        (arch_dir / "thresholds.json").write_text(json.dumps(info["thr"], indent=2), encoding="utf-8")
        (arch_dir / "sample_thresholds.json").write_text(json.dumps(info["sample_thr"], indent=2), encoding="utf-8")
        (arch_dir / "wombat_params.json").write_text(
            json.dumps({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in info["params"].items()}, indent=2),
            encoding="utf-8",
        )
        for fname, key in (("ci_image.csv", "image_ci"), ("ci_sample.csv", "sample_ci")):
            ci_rows = [
                {"method": m, "metric": met, "lower_95": iv[0], "upper_95": iv[1]}
                for m, vals in info[key].items()
                for met, iv in vals.items()
            ]
            pd.DataFrame(ci_rows).to_csv(arch_dir / fname, index=False)

        primary = _primary_method_for_arch(arch)
        for row_name in ([primary] if arch != "full" else ["single view, hafm", PROPOSED]):
            comp_image.append({"arch": arch, "method": row_name, **table_img.loc[row_name].to_dict()})
            comp_sample.append({"arch": arch, "method": row_name, **table_smp.loc[row_name].to_dict()})
            comp_val_sample.append({"arch": arch, "method": row_name, **val_smp.loc[row_name].to_dict()})

        print(f"\n=== [{arch.upper()}] Validation (sample level) ===")
        print(val_smp[["acc", "bal_acc", "f1_fake", "recall_fake", "specificity", "auc"]].round(3).to_string())
        print(f"\n=== [{arch.upper()}] Locked Test (sample level) ===")
        print(table_smp[["acc", "bal_acc", "f1_fake", "recall_fake", "specificity", "auc"]].round(3).to_string())

    # Append baselines once to comparison tables using the last evaluated info
    baseline_names = [
        "colour-statistics random forest (baseline)",
        "exposure iso flash random forest (shortcut)",
        "size file bpp random forest (shortcut)",
    ]
    for bname in baseline_names:
        comp_image.append({"arch": "baseline", "method": bname, **table_img.loc[bname].to_dict()})
        comp_sample.append({"arch": "baseline", "method": bname, **table_smp.loc[bname].to_dict()})
        comp_val_sample.append({"arch": "baseline", "method": bname, **val_smp.loc[bname].to_dict()})

    pd.DataFrame(comp_image).to_csv(out / "journal_comparison_image.csv", index=False)
    pd.DataFrame(comp_sample).to_csv(out / "journal_comparison_sample.csv", index=False)
    pd.DataFrame(comp_val_sample).to_csv(out / "journal_comparison_validation.csv", index=False)
    print(f"\nSaved unified comparison tables under {out}")


if __name__ == "__main__":
    main()

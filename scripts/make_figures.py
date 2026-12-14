"""Build the paper's figures from finished runs. Each figure is saved as PNG (300 dpi) and PDF, with the
exact numbers it plots in a CSV of the same name, so every mark traces to a file in runs/.

    python scripts/make_figures.py \
        --setup ours_only=runs/cv_imagenet_v1 \
        --setup sdb_trainonly=runs/cv_sdb_trainonly_v1 \
        --setup sdb_loro_taliouine=runs/cv_sdb_loro_taliouine_v1 \
        --main ours_only --out-dir paper/figures/v1

Figures: ROC curves (pooled and per camera), sample score distributions, confusion matrices, per-fold AUC,
calibration, matched-subset AUC with 95% CIs, feature correlation heatmap, PCA of frozen embeddings,
training curves and the external false-alarm rate. --main picks the run for single-run figures.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.build_paper_tables import METHODS as TABLE_METHODS, fold_table  # noqa: E402
from scripts.matched_subset_eval import load_oof, sample_predictions  # noqa: E402

# Validated categorical palette (fixed order); classes use a separate validated pair plus marker shape.
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
DASHES = {"proposed": "-", "colour": "--", "exif": ":"}  # secondary encoding: identical curves stay visible
METHOD_STYLE = {  # key in sample_predictions -> (label, colour)
    "proposed": ("Proposed", "#2a78d6"),
    "colour": ("Colour baseline", "#eb6834"),
    "exif": ("EXIF-only baseline", "#1baf7a"),
}
TABLE_STYLE = dict(zip(TABLE_METHODS, [("Proposed", "#2a78d6"), ("Single view (HAFM)", "#e87ba4"),
                                       ("Colour baseline", "#eb6834"), ("EXIF-only baseline", "#1baf7a"),
                                       ("Size baseline", "#eda100")]))
CLASS_STYLE = {0: ("Real", "#6250d6", "o"), 1: ("Fake", "#eb6834", "^")}
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#184f95", "#f0efec", "#e34948"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f0efec", "#2a78d6", "#0d366b"])
FEATURES = ["iso", "exposure_time_s", "f_number", "brightness_value", "flash_fired", "pixel_count",
            "file_size_bytes", "bits_per_pixel", "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
            "h_mean", "s_mean", "v_mean", "h_std", "s_std", "v_std"]


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "font.size": 9,
        "axes.titlesize": 10, "legend.frameon": False, "legend.fontsize": 8,
    })


def save(fig: plt.Figure, out: Path, name: str, data: pd.DataFrame) -> None:
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    data.to_csv(out / f"{name}.csv", index=False)
    plt.close(fig)


def roc_panel(ax: plt.Axes, s: pd.DataFrame, title: str, rows: list, **tags) -> None:
    for key, (label, colour) in METHOD_STYLE.items():
        if f"{key}_calibrated" not in s or s.y.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(s.y, s[f"{key}_calibrated"])
        auc = roc_auc_score(s.y, s[f"{key}_calibrated"])
        ax.plot(fpr, tpr, color=colour, ls=DASHES[key], lw=2.5 if key == "proposed" else 2,
                label=f"{label} (AUC {auc:.3f})", drawstyle="steps-post", zorder=3 if key == "proposed" else 2)
        rows += [{**tags, "method": label, "fpr": f, "tpr": t, "auc": auc} for f, t in zip(fpr, tpr)]
    ax.plot([0, 1], [0, 1], color=GRID, lw=1)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="False positive rate (real called fake)",
           ylabel="True positive rate (fake caught)", title=title)
    ax.legend(loc="lower right")


def fig_roc(samples: dict[str, pd.DataFrame], out: Path) -> None:
    fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 3.8), squeeze=False)
    rows: list = []
    for ax, (name, s) in zip(axes[0], samples.items()):
        roc_panel(ax, s, f"{name} ({len(s)} samples)", rows, setup=name)
    fig.suptitle("Pooled out-of-fold ROC, sample level", y=1.02)
    save(fig, out, "roc_pooled_sample", pd.DataFrame(rows))


def fig_roc_camera(s: pd.DataFrame, name: str, out: Path) -> None:
    cams = [c for c, part in s.groupby("camera") if part.y.nunique() == 2]
    fig, axes = plt.subplots(1, len(cams), figsize=(4 * len(cams), 3.8), squeeze=False)
    rows: list = []
    for ax, cam in zip(axes[0], cams):
        part = s[s.camera == cam]
        roc_panel(ax, part, f"{cam} ({len(part)} samples)", rows, setup=name, camera=cam)
    fig.suptitle(f"ROC within each camera, {name}", y=1.02)
    save(fig, out, "roc_by_camera", pd.DataFrame(rows))


def fig_scores(s: pd.DataFrame, name: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    rng = np.random.default_rng(0)
    rows = []
    for i, key in enumerate(METHOD_STYLE):
        for y, (label, colour, marker) in CLASS_STYLE.items():
            v = s.loc[s.y == y, f"{key}_calibrated"].to_numpy()
            x = i + (y - 0.5) * 0.36 + rng.uniform(-0.08, 0.08, len(v))
            ax.scatter(x, v, s=22, color=colour, marker=marker, edgecolor=SURFACE, linewidth=0.6,
                       label=label if i == 0 else None, zorder=3)
            rows += [{"method": METHOD_STYLE[key][0], "class": label, "group": g, "score": p}
                     for g, p in zip(s.loc[s.y == y, "group"], v)]
    ax.axhline(0.5, color=INK2, lw=1, ls="--")
    ax.text(-0.45, 0.52, "decision threshold", ha="left", va="bottom", color=INK2, fontsize=7)
    ax.set_xticks(range(len(METHOD_STYLE)), [v[0] for v in METHOD_STYLE.values()])
    ax.set(ylim=(-0.03, 1.03), ylabel="Calibrated fake score (per sample)",
           title=f"Out-of-fold sample scores by class, {name}")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="center right", bbox_to_anchor=(1.18, 0.5))
    save(fig, out, "score_distributions", pd.DataFrame(rows))


def fig_confusion(s: pd.DataFrame, name: str, out: Path) -> None:
    fig, axes = plt.subplots(1, len(METHOD_STYLE), figsize=(3.4 * len(METHOD_STYLE), 3))
    fig.subplots_adjust(wspace=0.35)
    rows = []
    for ax, (key, (label, _)) in zip(axes, METHOD_STYLE.items()):
        cm = confusion_matrix(s.y, (s[f"{key}_calibrated"] >= 0.5).astype(int), labels=[0, 1])
        ax.imshow(cm, cmap=SEQUENTIAL, vmin=0, vmax=max(1, cm.max()))
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, str(v), ha="center", va="center", fontsize=11,
                    color=SURFACE if v > cm.max() * 0.55 else INK)
            rows.append({"method": label, "true": ["real", "fake"][r], "predicted": ["real", "fake"][c], "count": v})
        ax.set_xticks([0, 1], ["Real", "Fake"]); ax.set_yticks([0, 1], ["Real", "Fake"])
        ax.set(xlabel="Predicted", ylabel="True" if ax is axes[0] else "", title=label); ax.grid(False)
    fig.suptitle(f"Sample-level confusion matrices at each fold's tuned threshold, {name}", y=1.04)
    save(fig, out, "confusion_matrices", pd.DataFrame(rows))


def fig_per_fold(setups: dict[str, list[Path]], out: Path) -> None:
    tables = pd.concat([fold_table(r, "sample").assign(setup=n, run=r.name) for n, rs in setups.items() for r in rs])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    names = list(setups)
    width = 0.8 / len(TABLE_METHODS)
    rng = np.random.default_rng(0)
    for j, method in enumerate(TABLE_METHODS):
        label, colour = TABLE_STYLE[method]
        for i, name in enumerate(names):
            v = tables[(tables.setup == name) & (tables.method == method)].auc.to_numpy()
            x0 = i - 0.4 + width * (j + 0.5)
            ax.scatter(x0 + rng.uniform(-width / 4, width / 4, len(v)), v, s=14, color=colour, alpha=0.8,
                       edgecolor=SURFACE, linewidth=0.5, zorder=3, label=label if i == 0 else None)
            ax.plot([x0 - width * 0.4, x0 + width * 0.4], [v.mean()] * 2, color=colour, lw=2.5, zorder=4)
    ax.set_xticks(range(len(names)), names)
    ax.set(ylabel="Sample-level AUC on the test fold", ylim=(0.45, 1.03),
           title="AUC per test fold (dots) and mean over folds (bar)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, out, "per_fold_auc", tables)


def fig_calibration(main: Path, name: str, image_rows: pd.DataFrame, out: Path) -> None:
    from scripts.matched_subset_eval import COLOUR, PROPOSED
    fig, ax = plt.subplots(figsize=(4.2, 4))
    bins = np.linspace(0, 1, 11)
    rows = []
    for column, key in ((PROPOSED, "proposed"), (COLOUR, "colour")):
        label, colour = METHOD_STYLE[key]
        p, y = image_rows[column].to_numpy(float), image_rows.y.to_numpy(int)
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        for b in range(10):
            m = idx == b
            if m.any():
                rows.append({"method": label, "bin_low": bins[b], "bin_high": bins[b + 1], "n": int(m.sum()),
                             "mean_score": p[m].mean(), "fraction_fake": y[m].mean()})
        part = pd.DataFrame([r for r in rows if r["method"] == label])
        ax.plot(part.mean_score, part.fraction_fake, color=colour, marker="o", ms=5, label=label)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Perfect calibration")
    ax.set(xlabel="Mean predicted fake probability (bin)", ylabel="Observed fraction fake",
           xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), title=f"Calibration, image level, {name}")
    ax.legend(loc="upper left")
    save(fig, out, "calibration_image_level", pd.DataFrame(rows))


def fig_matched(table: Path, run: str, out: Path) -> None:
    t = pd.read_csv(table)
    scopes = ["SM-G973F ISO 100/125/160, flash off", "camera=samsung SM-G973F", "camera=samsung SM-J600G"]
    t = t[(t.run == run) & t.scope.isin(scopes) & t.status.eq("ok")]
    by_label = {v[0]: v[1] for v in METHOD_STYLE.values()}
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for j, (label, colour) in enumerate(by_label.items()):
        part = t[t.method == label].set_index("scope").reindex(scopes)
        y = np.arange(len(scopes)) + (j - 1) * 0.22
        ax.errorbar(part.auc, y, xerr=[part.auc - part.auc_lower_95, part.auc_upper_95 - part.auc],
                    fmt="o", color=colour, ms=6, capsize=3, lw=1.5, label=label)
    ax.set_yticks(range(len(scopes)), [s.replace("camera=samsung ", "") + f" ({int(n)} samples)"
                                       for s, n in zip(scopes, t.groupby("scope").n_samples.first().reindex(scopes))])
    ax.invert_yaxis()
    ax.set(xlabel="Sample-level AUC with 95% group-bootstrap CI", xlim=(0.3, 1.03),
           title=f"Capture-matched subsets, {run}")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left")
    save(fig, out, "matched_subset_auc", t)


def fig_correlation(manifest: pd.DataFrame, audit: pd.DataFrame, out: Path) -> None:
    a = audit.copy()
    a["flash_fired"] = pd.to_numeric(a.flash_fired, errors="coerce")
    sample = a.groupby("group")[FEATURES + ["label"]].mean(numeric_only=True)
    corr = sample.rename(columns={"label": "label (fake = 1)"}).corr(method="pearson")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90); ax.set_yticks(range(len(corr)), corr.index)
    for (r, c), v in np.ndenumerate(corr.to_numpy()):
        if not np.isnan(v):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.5, color=SURFACE if abs(v) > 0.6 else INK)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Pearson correlation")
    ax.set_title(f"Correlation of capture and colour features with the label ({len(sample)} samples, "
                 "image values averaged per sample)")
    save(fig, out, "feature_correlation_heatmap", corr.reset_index().rename(columns={"index": "feature"}))


def fig_pca(embeddings: Path, manifest: pd.DataFrame, audit: pd.DataFrame, out: Path) -> None:
    from manifest_paths import normalize_manifest_paths
    z = np.load(embeddings, allow_pickle=True)
    meta = normalize_manifest_paths(pd.DataFrame({"path": z["paths"]}), columns=("path",)).merge(audit[["path", "label", "camera", "group"]], on="path", how="left")
    if meta.label.isna().any():
        raise SystemExit("embedding paths do not match the audit file")
    pca = PCA(n_components=2, random_state=0)
    xy = pca.fit_transform(StandardScaler().fit_transform(z["embeddings"]))
    meta["pc1"], meta["pc2"] = xy[:, 0], xy[:, 1]
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    fills = {"samsung SM-J600G": True, "samsung SM-G973F": False}
    for (y, cam), part in meta.groupby(["label", "camera"]):
        label, colour, marker = CLASS_STYLE[int(y)]
        filled = fills.get(cam)
        ax.scatter(part.pc1, part.pc2, s=26, marker=marker, linewidth=1.1,
                   facecolor=colour if filled else "none", edgecolor=colour if filled is not None else INK2,
                   label=f"{label}, {cam.replace('samsung ', '')}", zorder=3)
    ev = pca.explained_variance_ratio_ * 100
    ax.set(xlabel=f"PC1 ({ev[0]:.1f}% of variance)", ylabel=f"PC2 ({ev[1]:.1f}% of variance)",
           title="PCA of frozen ImageNet ConvNeXt-Tiny embeddings (311 images)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, out, "pca_frozen_embeddings", meta)


def fig_training(main: Path, name: str, out: Path) -> None:
    folds = sorted(main.glob("fold*/history_finetune.csv"))
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=True)
    rows = []
    for column, ax, title in (("loss", axes[0], "Training loss"), ("val_loss", axes[1], "Validation loss")):
        for f, colour in zip(folds, colours):
            h = pd.read_csv(f)
            epochs = np.arange(1, len(h) + 1)
            ax.plot(epochs, h[column], color=colour, lw=1.5, label=f"Test fold {f.parent.name[4:]}")
            ax.plot(epochs[-1], h[column].iloc[-1], "o", color=colour, ms=4)
            rows += [{"fold": f.parent.name, "curve": column, "epoch": e, "value": v}
                     for e, v in zip(epochs, h[column])]
        ax.set(xlabel="Fine-tuning epoch (dot = last epoch, early stopping)", title=title)
    axes[0].set_ylabel("Total loss")
    axes[1].legend(loc="upper right")
    fig.suptitle(f"Fine-tuning curves per fold, {name}", y=1.03)
    save(fig, out, "training_curves", pd.DataFrame(rows))


def fig_false_alarm(setups: dict[str, list[Path]], external: str, out: Path) -> None:
    from scripts.matched_subset_eval import PROPOSED
    rows = [pd.read_csv(r / external / "false_alarm_by_fold.csv").assign(setup=n, run=r.name)
            for n, rs in setups.items() for r in rs if (r / external / "false_alarm_by_fold.csv").is_file()]
    t = pd.concat(rows)
    t = t[t.method == PROPOSED]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    names = list(setups)
    rng = np.random.default_rng(0)
    for j, (level, colour, marker) in enumerate((("image", "#2a78d6", "o"), ("sample", "#eb6834", "s"))):
        for i, name in enumerate(names):
            v = t[(t.setup == name) & (t.level == level)].false_alarm_rate.to_numpy()
            x = i + (j - 0.5) * 0.3
            ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=22, color=colour, marker=marker,
                       edgecolor=SURFACE, linewidth=0.5, zorder=3, label=f"{level.capitalize()} level" if i == 0 else None)
            ax.plot([x - 0.1, x + 0.1], [v.mean()] * 2, color=colour, lw=2.5, zorder=4)
    ax.set_xticks(range(len(names)), names)
    ax.set(ylabel="Share of genuine Saffron-DB\nimages or samples called fake", ylim=(-0.03, 1.0),
           title="Proposed model false-alarm rate per fold model (dots) and mean (bar)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save(fig, out, "false_alarm_rate", t)


def main() -> None:
    from manifest_paths import normalize_manifest_paths
    from scripts.build_paper_tables import parse_setups

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", action="append", required=True, help="NAME=RUN[,RUN...]")
    ap.add_argument("--main", required=True, help="setup used for single-run figures (its first run)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--audit", default="data/audit_exif.csv")
    ap.add_argument("--matched-table", default="paper/tables/v1/matched_subset.csv")
    ap.add_argument("--embeddings", default="runs/frozen_embed_v2/frozen_embeddings.npz")
    ap.add_argument("--external", default="external_sdb_holdout")
    a = ap.parse_args()
    setups = parse_setups(a.setup)
    out = Path(a.out_dir)
    if out.exists():
        raise SystemExit(f"{out} exists: write each figure version to a new folder")
    manifest = normalize_manifest_paths(pd.read_csv(a.manifest))
    audit = normalize_manifest_paths(pd.read_csv(a.audit), columns=("path",))
    main_run = setups[a.main][0]
    image_rows = {n: load_oof(rs[0], Path(a.manifest), Path(a.audit)) for n, rs in setups.items()}
    samples = {n: sample_predictions(rows) for n, rows in image_rows.items()}
    out.mkdir(parents=True)
    style()
    fig_roc(samples, out)
    fig_roc_camera(samples[a.main], a.main, out)
    fig_scores(samples[a.main], a.main, out)
    fig_confusion(samples[a.main], a.main, out)
    fig_per_fold(setups, out)
    fig_calibration(main_run, a.main, image_rows[a.main], out)
    fig_matched(Path(a.matched_table), main_run.name, out)
    fig_correlation(manifest, audit, out)
    fig_pca(Path(a.embeddings), manifest, audit, out)
    fig_training(main_run, a.main, out)
    fig_false_alarm(setups, a.external, out)
    print(f"wrote {len(list(out.glob('*.png')))} figures to {out}")


if __name__ == "__main__":
    main()

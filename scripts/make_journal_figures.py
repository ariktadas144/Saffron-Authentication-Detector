"""Generate publication-ready figures and tables from trained weights, training logs, and split evaluations.

Each figure is saved as PNG (300 dpi) and vector PDF alongside a CSV of its exact plotted numbers:
    python scripts/make_journal_figures.py --run runs/journal_split_v1 --out-dir paper/figures/journal_v1 --tables-dir paper/tables/journal_v1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SMOKE = False
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ARCH_STYLE = {
    "cnn": ("CNN (ConvNeXt-Tiny)", "#2a78d6", "-"),
    "gnn": ("GNN (ConvNeXt + Grid-GAT)", "#eb6834", "--"),
    "full": ("Full (ConvNeXt + GNN + HAFM)", "#1baf7a", "-."),
}
STRATUM_STYLE = {
    ("original", 0): ("Original Real", "#2a78d6", "o"),
    ("saffron_db", 0): ("Saffron-DB Real", "#1baf7a", "s"),
    ("original", 1): ("Original Fake", "#eb6834", "^"),
}


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.9,
        "font.size": 9,
        "axes.titlesize": 10,
        "legend.frameon": False,
        "legend.fontsize": 8,
    })


def _save(fig: plt.Figure, out: Path, name: str, data: pd.DataFrame | None = None) -> None:
    if SMOKE:
        fig.text(.99, -.115, "SMOKE RUN  /  pipeline verification only", ha="right", color="#994119")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    if data is not None:
        data.to_csv(out / f"{name}.csv", index=False)
    plt.close(fig)


def _extract_metric(df: pd.DataFrame, arch: str, metric: str, val: bool = False) -> pd.Series | None:
    prefix = "val_" if val else ""
    candidates = (
        [f"{prefix}{metric}"]
        if metric == "loss"
        else [
            f"{prefix}{'hafm' if arch == 'full' else arch}_{metric}",
            f"{prefix}{metric}",
        ]
    )
    for col in candidates:
        if col in df.columns:
            return df[col]
    return None


def fig_training_curves(run_dir: Path, archs: list[str], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), sharex=True)
    rows = []
    warm_end = 0
    for arch in archs:
        label, colour, ls = ARCH_STYLE[arch]
        hw_p = run_dir / arch / "history_warmup.csv"
        hf_p = run_dir / arch / "history_finetune.csv"
        parts = []
        if hw_p.exists():
            hw = pd.read_csv(hw_p).assign(stage="warmup")
            warm_end = max(warm_end, len(hw))
            parts.append(hw)
        if hf_p.exists():
            parts.append(pd.read_csv(hf_p).assign(stage="finetune"))
        if not parts:
            continue
        hist = pd.concat(parts, ignore_index=True)
        epochs = np.arange(1, len(hist) + 1)

        tr_loss = _extract_metric(hist, arch, "loss", val=False)
        va_loss = _extract_metric(hist, arch, "loss", val=True)
        tr_auc = _extract_metric(hist, arch, "auc", val=False)
        va_auc = _extract_metric(hist, arch, "auc", val=True)
        tr_acc = _extract_metric(hist, arch, "acc", val=False)
        va_acc = _extract_metric(hist, arch, "acc", val=True)

        if tr_loss is not None and va_loss is not None:
            axes[0, 0].plot(epochs, tr_loss, color=colour, ls=":", alpha=0.75, label=f"{label} (train)")
            axes[0, 0].plot(epochs, va_loss, color=colour, ls="-", lw=2.1, label=f"{label} (val)")
            axes[1, 1].plot(epochs, va_loss - tr_loss, color=colour, ls=ls, label=label)
        if tr_auc is not None and va_auc is not None:
            axes[0, 1].plot(epochs, tr_auc, color=colour, ls=":", alpha=0.75)
            axes[0, 1].plot(epochs, va_auc, color=colour, ls="-", lw=2.1, label=label)
        if tr_acc is not None and va_acc is not None:
            axes[1, 0].plot(epochs, tr_acc, color=colour, ls=":", alpha=0.75)
            axes[1, 0].plot(epochs, va_acc, color=colour, ls="-", lw=2.1, label=label)

        for i, ep in enumerate(epochs):
            rows.append({
                "arch": arch,
                "epoch": int(ep),
                "stage": hist.loc[i, "stage"],
                "train_loss": float(tr_loss.iloc[i]) if tr_loss is not None else np.nan,
                "val_loss": float(va_loss.iloc[i]) if va_loss is not None else np.nan,
                "train_auc": float(tr_auc.iloc[i]) if tr_auc is not None else np.nan,
                "val_auc": float(va_auc.iloc[i]) if va_auc is not None else np.nan,
                "train_acc": float(tr_acc.iloc[i]) if tr_acc is not None else np.nan,
                "val_acc": float(va_acc.iloc[i]) if va_acc is not None else np.nan,
            })

    for ax in axes.flat:
        if warm_end > 0:
            ax.axvline(warm_end + 0.5, color=INK2, lw=1.0, ls="--", alpha=0.7)
    axes[0, 0].set(title="Loss (dotted = train, solid = val)", ylabel="Total loss")
    axes[0, 1].set(title="Validation ROC-AUC (dotted = train)", ylabel="AUC", ylim=(0.0, 1.05))
    axes[1, 0].set(title="Validation Accuracy (dotted = train)", xlabel="Epoch", ylabel="Accuracy", ylim=(0.0, 1.05))
    axes[1, 1].set(title="Generalization Gap (val_loss - train_loss)", xlabel="Epoch", ylabel="Loss gap")
    axes[1, 1].axhline(0.0, color=INK2, lw=0.8, ls=":")
    axes[0, 0].legend(fontsize=7, ncol=1, loc="upper right")
    axes[0, 1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Training & Validation Dynamics Across Separate Architectures (Warmup -> Fine-Tuning)", y=1.01)
    _save(fig, out, "fig1_training_curves", pd.DataFrame(rows))


def fig_weight_distributions_and_norms(wa_dir: Path, archs: list[str], out: Path) -> None:
    stats = pd.read_csv(wa_dir / "weight_layer_stats.csv")
    dist = np.load(wa_dir / "weight_distributions_sample.npz")
    hafm = pd.read_csv(wa_dir / "hafm_and_wombat_params.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    fig.subplots_adjust(wspace=0.34)

    # Panel A: Violin/box of trained weight values by architectural module for full (or available archs)
    mod_order = ["convnext_stem", "convnext_stage_0", "convnext_stage_1", "convnext_stage_2",
                 "convnext_stage_3", "gnn_gat_0", "gnn_gat_1", "hafm_fusion", "head_cnn", "head_gnn", "head_hafm"]
    present_mods = [m for m in mod_order if any(f"{a}__{m}" in dist.files for a in archs)]
    target_arch = "full" if "full" in archs else archs[-1]
    data_v, labels_v = [], []
    for m in present_mods:
        key = f"{target_arch}__{m}"
        if key in dist.files:
            data_v.append(dist[key])
            labels_v.append(m.replace("convnext_", "").replace("_fusion", ""))
    if data_v:
        parts = axes[0].violinplot(data_v, showmedians=True, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor("#2a78d6")
            pc.set_alpha(0.65)
        parts["cmedians"].set_color(INK)
        axes[0].axhline(0.0, color=INK2, lw=0.8, ls="--")
        axes[0].set_xticks(range(1, len(labels_v) + 1), labels_v, rotation=40, ha="right")
    axes[0].set(title=f"Trained Kernel Weight Distributions ({target_arch.upper()})", ylabel="Weight value")

    # Panel B: Effective rank by stage across architectures
    rank_df = stats.dropna(subset=["effective_rank"]).groupby(["arch", "module"], as_index=False)["effective_rank"].mean()
    mods_r = [m for m in mod_order if m in set(rank_df["module"])]
    x = np.arange(len(mods_r))
    w_bar = 0.25
    for idx, arch in enumerate(archs):
        label, colour, _ = ARCH_STYLE[arch]
        sub = rank_df[rank_df["arch"] == arch].set_index("module").reindex(mods_r)
        axes[1].bar(x + (idx - 1) * w_bar, sub["effective_rank"].fillna(0), width=w_bar, color=colour, label=label)
    axes[1].set_xticks(x, [m.replace("convnext_", "").replace("_fusion", "") for m in mods_r], rotation=40, ha="right")
    axes[1].set(title="Mean Spectral Effective Rank by Module", ylabel="Effective rank (exp(H))")
    axes[1].legend(fontsize=7.5)

    # Panel C: Learned HAFM fusion alpha & Wombat-OA head weights
    if "full" in set(hafm["arch"]):
        row = hafm[hafm["arch"] == "full"].iloc[0]
        names_p = ["HAFM alpha\n(CNN)", "HAFM 1-alpha\n(GNN)", "Wombat\na_cnn", "Wombat\na_gnn", "Wombat\na_hafm"]
        vals_p = [
            row["hafm_alpha_cnn_weight"], row["hafm_gnn_weight"],
            row["wombat_a_cnn"], row["wombat_a_gnn"], row["wombat_a_hafm"],
        ]
        cols_p = ["#2a78d6", "#eb6834", "#2a78d6", "#eb6834", "#1baf7a"]
        axes[2].bar(range(len(names_p)), vals_p, color=cols_p, alpha=0.88)
        axes[2].set_xticks(range(len(names_p)), names_p, rotation=25, ha="right")
        axes[2].set(ylim=(0, 1.05), title="Learned Fusion & Wombat-OA Head Weights", ylabel="Weight / Share")
    else:
        axes[2].text(0.5, 0.5, "Full model not present", ha="center", va="center")
    fig.suptitle("Trained Model Weight Spectrum, Effective Rank & Learned Fusion Parameters", y=1.03)
    _save(fig, out, "fig2_weight_distributions_and_norms", stats)


def fig_convnext_adaptation_and_filters(wa_dir: Path, archs: list[str], out: Path) -> None:
    delta = pd.read_csv(wa_dir / "convnext_weight_delta.csv")
    filters = np.load(wa_dir / "stem_filters.npz")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    mod_order = ["convnext_stem", "convnext_stage_0", "convnext_stage_1", "convnext_stage_2", "convnext_stage_3", "convnext_norm"]
    mods = [m for m in mod_order if m in set(delta["module"])]
    x = np.arange(len(mods))
    w_bar = 0.25
    for idx, arch in enumerate(archs):
        label, colour, _ = ARCH_STYLE[arch]
        sub = delta[delta["arch"] == arch].set_index("module").reindex(mods)
        axes[0].bar(x + (idx - 1) * w_bar, sub["relative_delta"].fillna(0), width=w_bar, color=colour, label=label)
    axes[0].set_xticks(x, [m.replace("convnext_", "") for m in mods], rotation=25, ha="right")
    axes[0].set(title="ConvNeXt-Tiny distance from rebuilt reference", ylabel="Relative L2 distance ||W - W0|| / ||W0||")
    axes[0].legend(fontsize=7.5)

    # Panel B: First 36 trained ConvNeXt stem 4x4 RGB filters from full (or last arch)
    key = "full" if "full" in filters.files else archs[-1]
    w_stem = filters[key]  # (4, 4, 3, 96)
    n_show = min(36, w_stem.shape[-1])
    grid_n = 6
    tile = np.ones((grid_n * 5 - 1, grid_n * 5 - 1, 3), dtype=np.float32) * 0.95
    for k in range(n_show):
        r, c = divmod(k, grid_n)
        fk = w_stem[:, :, :, k]
        lo, hi = fk.min(), fk.max()
        fk_norm = (fk - lo) / max(hi - lo, 1e-8)
        tile[r * 5:r * 5 + 4, c * 5:c * 5 + 4, :] = fk_norm
    axes[1].imshow(tile, interpolation="nearest")
    axes[1].set_xticks([]); axes[1].set_yticks([])
    axes[1].grid(False)
    axes[1].set(title=f"First {n_show} Trained Stem 4x4 RGB Filters ({key.upper()})")
    _save(fig, out, "fig3_convnext_weight_adaptation_and_filters", delta)


def fig_trainval_embeddings(wa_dir: Path, archs: list[str], out: Path) -> None:
    z = np.load(wa_dir / "train_val_embeddings.npz", allow_pickle=False)
    labels = z["labels"]
    sources = z["sources"]
    splits = z["splits"]

    fig, axes = plt.subplots(1, len(archs), figsize=(4.5 * len(archs), 4.1), squeeze=False)
    rows = []
    for ax, arch in zip(axes[0], archs):
        xy = z[f"{arch}_pca2d"]
        ev = z[f"{arch}_explained_var"] * 100
        for (src, lbl), (sname, colour, _) in STRATUM_STYLE.items():
            for sp, fill, alpha, size in (("train", True, 0.72, 24), ("val", False, 0.95, 42)):
                m = (sources == src) & (labels == lbl) & (splits == sp)
                if not m.any():
                    continue
                ax.scatter(
                    xy[m, 0], xy[m, 1],
                    s=size,
                    marker="o" if sp == "train" else "D",
                    facecolor=colour if fill else "none",
                    edgecolor=colour,
                    alpha=alpha,
                    linewidth=1.1,
                    label=f"{sname} ({sp})" if ax is axes[0, 0] else None,
                )
        for i in range(len(labels)):
            rows.append({
                "arch": arch, "pc1": float(xy[i, 0]), "pc2": float(xy[i, 1]),
                "label": int(labels[i]), "source": str(sources[i]), "split": str(splits[i]),
            })
        ax.set(
            xlabel=f"PC1 ({ev[0]:.1f}%)",
            ylabel=f"PC2 ({ev[1]:.1f}%)" if ax is axes[0, 0] else "",
            title=ARCH_STYLE[arch][0],
        )
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(-0.02, -0.18), ncol=3, fontsize=7.5)
    fig.suptitle("Fine-Tuned Train & Validation Feature Manifold (PCA Fitted on Train Weights)", y=1.02)
    _save(fig, out, "fig4_trainval_embedding_manifold", pd.DataFrame(rows))


def fig_spatial_interpretability(wa_dir: Path, out: Path) -> None:
    z = np.load(wa_dir / "spatial_interpretability.npz", allow_pickle=False)
    imgs = z["images_uint8"]
    strata = z["strata"]
    splits = z["splits"]
    # Pick 1 sample per stratum (3 rows)
    pick_idx = []
    for s in ("Original Real", "Saffron-DB Real", "Original Fake"):
        matches = np.where(strata == s)[0]
        if len(matches):
            pick_idx.append(int(matches[0]))

    cols = [("Input Image", None)]
    if "cnn_gradcam" in z.files:
        cols.append(("CNN Grad-CAM", "cnn_gradcam"))
    if "gnn_centrality" in z.files:
        cols.append(("GNN Node Centrality", "gnn_centrality"))
    if "hafm_attention" in z.files:
        cols.append(("Full HAFM Attention", "hafm_attention"))

    fig, axes = plt.subplots(len(pick_idx), len(cols), figsize=(2.7 * len(cols), 2.5 * len(pick_idx)), squeeze=False)
    rows = []
    for r, idx in enumerate(pick_idx):
        img = imgs[idx]
        S = img.shape[0]
        for c, (col_title, key) in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(img)
            if key is not None:
                hm = z[key][idx]
                hm_norm = (hm - hm.min()) / max(hm.max() - hm.min(), 1e-8)
                if np.ptp(hm) <= 1e-8:
                    ax.text(.5, .5, "No spatial contrast", transform=ax.transAxes,
                            ha="center", color="white", backgroundcolor=INK)
                else:
                    ax.imshow(hm_norm, cmap="inferno", alpha=0.52, extent=(0, S, S, 0), interpolation="bilinear")
                rows.append({
                    "stratum": str(strata[idx]), "split": str(splits[idx]), "map": key,
                    "min": float(hm.min()), "max": float(hm.max()), "mean": float(hm.mean()),
                })
            if r == 0:
                ax.set_title(col_title)
            if c == 0:
                ax.set_ylabel(f"{strata[idx]}\n({splits[idx]})", fontsize=8.5)
            ax.set_xticks([]); ax.set_yticks([])
            ax.grid(False)
    fig.suptitle("Trained-Weight Spatial & Graph Interpretability on Train/Validation Samples", y=1.02)
    _save(fig, out, "fig5_spatial_interpretability_weights", pd.DataFrame(rows))


def fig_gnn_topology_and_entropy(wa_dir: Path, out: Path) -> None:
    z = np.load(wa_dir / "spatial_interpretability.npz", allow_pickle=False)
    stat_p = wa_dir / "attention_stats_trainval.csv"
    stats = pd.read_csv(stat_p) if stat_p.exists() else pd.DataFrame()

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.9))
    fig.subplots_adjust(wspace=0.32)
    if "gnn_att1" in z.files:
        strata = z["strata"]
        for ax, target_s, title in (
            (axes[0], "Original Real", "GNN Edge Graph: Original Real"),
            (axes[1], "Original Fake", "GNN Edge Graph: Original Fake"),
        ):
            matches = np.where(strata == target_s)[0]
            if len(matches):
                idx = int(matches[0])
                img = z["images_uint8"][idx]
                att = z["gnn_att1"][idx].mean(axis=-1)  # (N, N)
                cent = z["gnn_centrality"][idx]
                h, w = cent.shape
                S = img.shape[0]
                ax.imshow(img, alpha=0.72)
                xs = (np.arange(w) + 0.5) * (S / w)
                ys = (np.arange(h) + 0.5) * (S / h)
                gx, gy = np.meshgrid(xs, ys)
                gx_f, gy_f = gx.ravel(), gy.ravel()
                # Draw strongest cross-node edges (top 12% non-self)
                off_diag = att.copy()
                np.fill_diagonal(off_diag, 0.0)
                thresh = np.percentile(off_diag[off_diag > 0], 85) if (off_diag > 0).any() else 1.0
                for i in range(h * w):
                    for j in range(h * w):
                        if i != j and off_diag[i, j] >= thresh:
                            ax.plot([gx_f[i], gx_f[j]], [gy_f[i], gy_f[j]], color="#2a78d6",
                                    lw=0.6 + 2.2 * (off_diag[i, j] / off_diag.max()), alpha=0.65)
                sc = ax.scatter(gx_f, gy_f, c=cent.ravel(), cmap="viridis", s=26, edgecolor=SURFACE, lw=0.4, zorder=4)
                ax.set_title(title)
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

    if not stats.empty:
        sub = stats[stats["metric"] == "hafm_spatial_entropy"]
        if sub.empty:
            sub = stats
        groups_order = [("original", 0, "Orig Real"), ("saffron_db", 0, "SDB Real"), ("original", 1, "Orig Fake")]
        box_data, box_labels = [], []
        for src, lbl, name in groups_order:
            v = sub[(sub["source"] == src) & (sub["label"] == lbl)]["value"].to_numpy()
            if len(v):
                box_data.append(v)
                box_labels.append(name)
        if box_data:
            bp = axes[2].boxplot(box_data, patch_artist=True)
            axes[2].set_xticks(range(1, len(box_labels) + 1), box_labels)
            for patch, col in zip(bp["boxes"], ["#2a78d6", "#1baf7a", "#eb6834"]):
                patch.set_facecolor(col)
                patch.set_alpha(0.75)
            axes[2].set(title=f"Train/Val {sub['metric'].iloc[0].replace('_', ' ').title().replace('Hafm', 'HAFM').replace('Gat1', 'GAT-1')}", ylabel="Shannon entropy (nats)")
    fig.suptitle("Learned Grid-GAT Spatial Graph Topology & Attention Concentration", y=1.03)
    _save(fig, out, "fig6_gnn_graph_attention_and_entropy", stats)


METRICS = ["Accuracy", "Recall", "Precision", "F1"]
FUSION = "PROPOSED: Wombat-OA + weighted beam + log-prob fusion"


def development_scores(run, archs):
    from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
    scores, rows = {}, []
    reference = None
    for arch in archs:
        folder = run / arch
        df = pd.read_csv(folder / "preds_val.csv")
        ids = df[["path", "group", "y", "source"]].sort_values("path").reset_index(drop=True)
        if reference is not None and not ids.equals(reference):
            raise ValueError("Validation rows differ between architectures")
        reference = ids
        grouped = df.groupby("group")
        if df.path.duplicated().any() or ids.isna().any().any() or grouped.y.nunique().max() != 1:
            raise ValueError("Invalid group labels or repeated validation paths")
        y = grouped.y.first()
        if set(y) != {0, 1}:
            raise ValueError("Both validation classes are required")
        methods = {arch.upper(): FUSION if arch == "full" else f"single view, {arch}"}
        if arch == archs[-1]:
            for prefix, name in [("colour-", "Colour RF"), ("exposure ", "EXIF RF"), ("size ", "Size RF")]:
                for col in df:
                    if col.startswith(prefix):
                        methods[name] = col
        thresholds = json.loads((folder / "sample_thresholds.json").read_text())
        for name, col in methods.items():
            p = grouped[col].mean()
            if not df[col].between(0, 1).all():
                raise ValueError(f"Invalid scores in {col}")
            scores[name] = p
            threshold = thresholds.get(col, 0.5)
            pred = (p >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
            rows.append(dict(model=name, method=col, groups=len(y), images=len(df),
                             threshold=threshold, TN=tn, FP=fp, FN=fn, TP=tp,
                             Accuracy=accuracy_score(y, pred), Recall=recall_score(y, pred),
                             Precision=precision_score(y, pred, zero_division=0),
                             F1=f1_score(y, pred), AUC=roc_auc_score(y, p)))
    return pd.DataFrame(rows).set_index("model"), pd.DataFrame(scores), y


def heat(ax, frame, cmap="Blues", low=0, high=1, fmt=".2f"):
    ax.grid(False)
    ax.imshow(frame.values, cmap=cmap, aspect="auto", vmin=low, vmax=high)
    ax.set_xticks(range(len(frame.columns)), frame.columns)
    ax.set_yticks(range(len(frame)), frame.index)
    for (i, j), v in np.ndenumerate(frame.values):
        dark = v > high * .65 or (low < 0 and v < -.65)
        ax.text(j, i, format(v, fmt) if np.isfinite(v) else "—", ha="center",
                va="center", color="white" if dark else INK)


def fig_model_comparison_and_eval(run, archs, out):
    table, scores, y = development_scores(run, archs)
    names = [a.upper() for a in archs]
    note = f"Validation • {len(y)} physical samples ({sum(y)} fake) • validation-tuned thresholds"
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained")
    for name in names:
        fpr, tpr, _ = roc_curve(y, scores[name])
        axes[0].plot(fpr, tpr, label=f"{name}  {table.loc[name, 'AUC']:.3f}")
    axes[0].plot([0, 1], [0, 1], ":", color=INK2)
    axes[0].set(title="ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend(loc="lower right")
    heat(axes[1], table[["AUC", "Recall", "F1"]])
    axes[1].set_title("Models and shortcuts")
    row = table.loc[names[-1]]
    labels = ["Real", "Fake"]
    cm = pd.DataFrame([[row.TN, row.FP], [row.FN, row.TP]], index=labels, columns=labels)
    heat(axes[2], cm, high=cm.values.max(), fmt=".0f")
    axes[2].set(title=f"{names[-1]} confusion matrix", xlabel="Predicted", ylabel="Actual")
    fig.suptitle(note)
    _save(fig, out, "fig7_model_and_baseline_comparison", table.reset_index())
    scores.assign(y=y).to_csv(out / "validation_group_scores.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    frames = []
    for ax, method in zip(axes, ["pearson", "spearman"]):
        corr = scores.corr(method=method)
        heat(ax, corr, "RdBu_r", -1, 1)
        ax.tick_params(axis="x", labelrotation=35)
        ax.set_title(method.title())
        frames.append(corr.rename_axis("model").reset_index().assign(method=method))
    fig.suptitle(f"Validation • correlations of mean fake probabilities across {len(y)} groups")
    _save(fig, out, "fig8_prediction_correlations", pd.concat(frames))

    metrics = table.loc[names, METRICS] * 100
    fig, ax = plt.subplots(figsize=(9, 4.2))
    metrics.T.plot.bar(ax=ax, color=[ARCH_STYLE[a][1] for a in archs], rot=0, width=.78)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set(ylim=(0, 112), ylabel="Score (%)", title=note)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.09))
    fig.text(.5, -.06, "Fake is positive. FULL includes Wombat-OA fusion.", ha="center")
    _save(fig, out, "fig9_architecture_metrics", metrics.reset_index())

    # Selected authentication/adulteration studies, numbered as in the supplied review.
    literature = pd.DataFrame.from_dict({
        "[2] Elaraby 2023 · RGB": [99, 99, 97, 98],
        "[3] Alighaleh 2023 · RGB RBF": [99.52, None, None, None],
        "[10] Amin 2023 · SaffNet (80/20)": [98, 97, 97, 96],
        "[11] Bukhari 2026 · ensemble": [98.61, 98.65, 98.03, 98.17],
    }, orient="index", columns=METRICS)
    comparison = pd.concat([metrics.add_prefix("Validation · ", axis=0), literature])
    fig, ax = plt.subplots(figsize=(8.5, 5))
    heat(ax, comparison, high=100)
    ax.axhline(len(names)-.5, color=INK, lw=2)
    ax.set_title("Validation and reported literature scores (%)", pad=14)
    fig.text(.5, .02, "[10] Amin et al., Table 4, gradient boosting. Dashes = unreported. Protocols differ.", ha="center")
    _save(fig, out, "fig10_literature_context", comparison.rename_axis("study").reset_index())


def fig_saffnet_training(wa, out):
    """Adapt Amin et al. (2023), Figs. 6-8, using only training images."""
    from PIL import Image
    from scipy.ndimage import label
    z = np.load(wa / "train_val_embeddings.npz")
    train = z["splits"] == "train"
    fig, axes = plt.subplots(3, 4, figsize=(9, 7), layout="constrained")
    stats, counts = [], []
    for r, ((source, target), (name, color, _)) in enumerate(STRATUM_STYLE.items()):
        mask = train & (z["sources"] == source) & (z["labels"] == target)
        counts.append(dict(stratum=name, images=mask.sum(), groups=len(set(z["groups"][mask]))))
        for ax in axes[r]:
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r, 0].set_ylabel(name)
        if not mask.any():
            continue
        path = str(z["paths"][mask][0]).replace(chr(92), "/")
        with Image.open(ROOT / path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((512, 512))
            gray = np.asarray(rgb.convert("L"))
        hist = np.bincount(gray.ravel(), minlength=256) / gray.size
        mass = hist.cumsum()
        moment = (hist * np.arange(256)).cumsum()
        variance = (moment[-1]*mass - moment)**2 / np.maximum(mass*(1-mass), 1e-15)
        threshold = int(variance.argmax())
        binary = gray > threshold
        regions, n = label(binary, structure=np.ones((3, 3)))
        axes[r, 0].imshow(rgb)
        axes[r, 1].imshow(gray, cmap="gray", vmin=0, vmax=255)
        axes[r, 2].imshow(binary, cmap="gray")
        axes[r, 3].imshow(np.ma.masked_equal(regions, 0), cmap="turbo", interpolation="nearest")
        stats.append(dict(stratum=name, path=path, threshold=threshold, bright_regions=n))
    for ax, title in zip(axes[0], ["RGB", "Grayscale", "Otsu threshold", "Connected regions"]):
        ax.set_title(title)
    fig.suptitle("Training examples | SaffNet preprocessing demonstration")
    fig.text(.5, -.04, "Bright regions may include background. These masks are not model inputs.", ha="center")
    _save(fig, out, "fig14_saffnet_preprocessing", pd.DataFrame(stats))
    frame = pd.DataFrame(counts).set_index("stratum")
    fig, ax = plt.subplots(figsize=(8, 4))
    frame.plot.bar(ax=ax, rot=0, color=["#28649b", "#b95b23"])
    for bars in ax.containers:
        ax.bar_label(bars, padding=3)
    ax.set(title="Training distribution by dataset and class", xlabel="", ylabel="Count",
           ylim=(0, frame.values.max()*1.25))
    ax.legend(loc="upper right", ncol=2)
    _save(fig, out, "fig15_training_distribution", frame.reset_index())


def fig_training_correlations(wa, archs, out):
    z = np.load(wa / "train_val_embeddings.npz")
    mask = z["splits"] == "train"
    values = {"SDB": (z["sources"][mask] == "saffron_db").astype(int),
              "Fake": z["labels"][mask]}
    for arch in archs:
        values[arch.upper()] = z[f"{arch}_pca2d"][mask, 0]
    frame = pd.DataFrame(values).groupby(z["groups"][mask]).mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    frames = []
    for ax, method in zip(axes, ("pearson", "spearman")):
        corr = frame.corr(method=method)
        heat(ax, corr, "RdBu_r", -1, 1)
        ax.set_title(method.title())
        frames.append(corr.rename_axis("variable").reset_index().assign(method=method))
    fig.suptitle(f"Training only | source, class and first principal component | {len(frame)} groups")
    fig.text(.5, -.05, "SDB = Saffron-DB source. Model columns are group means of PC1. Component signs are arbitrary.", ha="center")
    _save(fig, out, "fig13_training_source_correlations", pd.concat(frames))


def fig_stage_probes(wa, out):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    z = np.load(wa / "train_val_embeddings.npz")
    feat = np.load(wa / "cnn_stages.npz")
    if not np.array_equal(z["paths"], feat["paths"]):
        raise ValueError("Stage features do not match this run")
    meta = pd.DataFrame({k: z[k] for k in ("groups", "labels", "splits", "sources")})
    if meta.groupby("groups").nunique().max().max() > 1:
        raise ValueError("Mixed group or split leakage")
    groups = meta.groupby("groups").first()
    train = groups.splits.eq("train").to_numpy()
    val = groups.splits.eq("val").to_numpy()
    y = groups.labels.to_numpy()
    pools = [np.flatnonzero(train & (y == c)) for c in (0, 1)]
    maximum = min(map(len, pools))
    shots = sorted({min(k, maximum) for k in (1, 2, 4, 8, 16, maximum)})
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for i in range(4):
        x = pd.DataFrame(feat[f"stage_{i}"]).groupby(meta.groups).mean().loc[groups.index].values
        x = StandardScaler().fit(x[train]).transform(x)
        rng = np.random.default_rng(42)
        for repeat in range(50):
            perm = [rng.permutation(p) for p in pools]
            for k in shots:
                centers = np.stack([x[p[:k]].mean(axis=0) for p in perm])
                distances = np.linalg.norm(x[val, None] - centers, axis=-1)
                score = balanced_accuracy_score(y[val], distances.argmin(axis=1))
                rows.append(dict(stage=i, shots=k, repeat=repeat, balanced_accuracy=100*score))
    data = pd.DataFrame(rows)
    means = data.groupby(["shots", "stage"]).balanced_accuracy.mean().unstack()
    means.plot(ax=axes[0], marker="o", xticks=shots)
    axes[0].set(xlabel="Support groups per class", ylabel="Balanced accuracy (%)",
                title="Support size", ylim=(0, 105))
    axes[0].legend(title="Stage", ncol=2)
    axes[1].plot(means.columns, means.iloc[-1], "o-", color="#12836a")
    axes[1].set(xticks=range(4), xlabel="ConvNeXt stage", ylabel="Balanced accuracy (%)",
                title=f"Feature depth at {maximum} groups per class", ylim=(0, 105))
    fig.suptitle("Validation • nearest centroids on frozen CNN features • 50 support draws")
    fig.text(.5, -.06, "CNN and scaling fitted on all training data. Only the centroid support changes.", ha="center")
    _save(fig, out, "fig11_support_and_stage_probes", data)


def fig_examples(wa, run, archs, out):
    z = np.load(wa / "spatial_interpretability.npz")
    tv = np.load(wa / "train_val_embeddings.npz")
    lookup = dict(zip(tv["paths"], tv["groups"]))
    table, scores, y = development_scores(run, archs)
    idx = np.flatnonzero(z["splits"] == "val")
    if not len(idx):
        return
    fig, axes = plt.subplots(2, len(idx), figsize=(2.2*len(idx), 4.4), squeeze=False,
                             height_ratios=[2, 1], layout="constrained")
    rows = []
    for j, i in enumerate(idx):
        g = lookup[z["paths"][i]]
        axes[0,j].imshow(z["images_uint8"][i])
        axes[0,j].axis("off")
        axes[0,j].set_title(f"{z['strata'][i]}\n{g}")
        ax = axes[1,j]
        ax.axis("off")
        for k, a in enumerate(archs):
            name = a.upper()
            p = scores.loc[g, name]
            pred = int(p >= table.loc[name, "threshold"])
            ax.text(.5, .85-.32*k, f"{name}   {p:.2f}   {['Real','Fake'][pred]}",
                    ha="center", color="#097360" if pred == y[g] else "#b03f1f")
            rows.append(dict(group=g, path=z["paths"][i], model=name, actual=y[g], p_fake=p, prediction=pred))
    fig.suptitle("Validation examples • group mean P(fake) and tuned decision • errors in orange")
    _save(fig, out, "fig12_validation_examples", pd.DataFrame(rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tables-dir", default=None)
    a = ap.parse_args()

    run_dir = Path(a.run)
    run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
    out_dir = Path(a.out_dir)
    out_dir = out_dir if out_dir.is_absolute() else ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    wa_dir = run_dir / "weight_analysis"
    exp_cfg = json.loads((run_dir / "experiment_config.json").read_text(encoding="utf-8"))
    archs = [arch for arch in exp_cfg.get("archs", ["cnn", "gnn", "full"]) if (run_dir / arch).is_dir()]

    global SMOKE
    SMOKE = exp_cfg.get("smoke", False)
    if wa_dir.is_dir():
        with np.load(wa_dir / "train_val_embeddings.npz") as z:
            if set(z["splits"]) != {"train", "val"}:
                raise ValueError("Only training and validation embeddings are allowed")
            val = z["splits"] == "val"
            if set(z["groups"][val]) & set(z["groups"][~val]):
                raise ValueError("Train/validation group overlap")
            expected = sorted(zip(z["groups"][val], z["labels"][val]))
            for arch in archs:
                pred = pd.read_csv(run_dir / arch / "preds_val.csv")
                if sorted(zip(pred.group, pred.y)) != expected:
                    raise ValueError("Validation groups disagree with embedding metadata")
        with np.load(wa_dir / "spatial_interpretability.npz") as maps:
            if not set(maps["splits"]) <= {"train", "val"}:
                raise ValueError("Unexpected spatial split")
    _style()
    fig_training_curves(run_dir, archs, out_dir)
    if wa_dir.is_dir():
        fig_weight_distributions_and_norms(wa_dir, archs, out_dir)
        fig_convnext_adaptation_and_filters(wa_dir, archs, out_dir)
        fig_trainval_embeddings(wa_dir, archs, out_dir)
        if __package__:
            from .journal_correlations import diagnostics
        else:
            from journal_correlations import diagnostics
        diagnostics(run_dir, wa_dir, archs, out_dir, _save)
        fig_training_correlations(wa_dir, archs, out_dir)
        fig_saffnet_training(wa_dir, out_dir)
        fig_spatial_interpretability(wa_dir, out_dir)
        fig_gnn_topology_and_entropy(wa_dir, out_dir)
    if archs:
        fig_model_comparison_and_eval(run_dir, archs, out_dir)
        if (wa_dir / "cnn_stages.npz").exists():
            fig_stage_probes(wa_dir, out_dir)
        if wa_dir.is_dir():
            fig_examples(wa_dir, run_dir, archs, out_dir)

    if a.tables_dir:
        tdir = Path(a.tables_dir)
        tdir = tdir if tdir.is_absolute() else ROOT / tdir
        tdir.mkdir(parents=True, exist_ok=True)
        for src in (
            out_dir / "fig9_architecture_metrics.csv",
            out_dir / "fig10_literature_context.csv",
            run_dir / "journal_comparison_validation.csv",
            wa_dir / "weight_layer_stats.csv",
            wa_dir / "convnext_weight_delta.csv",
            wa_dir / "hafm_and_wombat_params.csv",
            wa_dir / "attention_stats_trainval.csv",
        ):
            if src.exists():
                (tdir / src.name).write_bytes(src.read_bytes())

    print(f"Wrote {len(list(out_dir.glob('*.png')))} publication figures to {out_dir}")


if __name__ == "__main__":
    main()

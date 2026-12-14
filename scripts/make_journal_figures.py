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
    axes[0].set(title="ConvNeXt-Tiny Weight Adaptation from Initialization", ylabel="Relative L2 drift ||W - W0|| / ||W0||")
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


def fig_model_comparison_and_eval(run_dir: Path, archs: list[str], out: Path) -> None:
    smp = pd.read_csv(run_dir / "journal_comparison_sample.csv")
    val_smp = pd.read_csv(run_dir / "journal_comparison_validation.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    fig.subplots_adjust(wspace=0.38)

    # Panel A: Grouped bar chart of Validation vs Locked Test AUC
    methods_show = smp["method"].tolist()
    short_names = [
        m.replace("PROPOSED: Wombat-OA + weighted beam + log-prob fusion", "Full + Wombat-OA")
        .replace("single view, cnn", "CNN (ConvNeXt)")
        .replace("single view, gnn", "GNN (Grid-GAT)")
        .replace("single view, hafm", "Full (HAFM)")
        .replace("colour-statistics random forest (baseline)", "Colour RF")
        .replace("exposure iso flash random forest (shortcut)", "EXIF RF")
        .replace("size file bpp random forest (shortcut)", "Size RF")
        for m in methods_show
    ]
    x = np.arange(len(methods_show))
    w = 0.36
    axes[0].bar(x - w / 2, val_smp["auc"].fillna(0), width=w, color="#2a78d6", label="Validation (orig+SDB)")
    axes[0].bar(x + w / 2, smp["auc"].fillna(0), width=w, color="#eb6834", label="Locked Test (SDB real / Orig fake)")
    axes[0].set_xticks(x, short_names, rotation=32, ha="right")
    axes[0].set(ylim=(0.0, 1.08), ylabel="Sample-level ROC-AUC", title="Validation vs Locked Test AUC")
    axes[0].legend(fontsize=7.5)

    # Panel B: Sample-level ROC curves on Validation (unconfounded real sources) and Locked Test
    roc_rows = []
    for arch in archs:
        label, colour, ls = ARCH_STYLE[arch]
        pred_p = run_dir / arch / "preds_val.csv"
        if not pred_p.exists():
            continue
        df = pd.read_csv(pred_p)
        col = "single view, cnn" if arch == "cnn" else ("single view, gnn" if arch == "gnn" else "PROPOSED: Wombat-OA + weighted beam + log-prob fusion")
        # Group aggregate
        g_df = df.groupby("group", sort=True).agg(y=("y", "first"), p=(col, "mean")).reset_index()
        if g_df["y"].nunique() == 2:
            fpr, tpr, _ = roc_curve(g_df["y"], g_df["p"])
            auc_v = roc_auc_score(g_df["y"], g_df["p"])
            axes[1].plot(fpr, tpr, color=colour, ls=ls, label=f"{label} (AUC {auc_v:.3f})")
            roc_rows += [{"split": "val", "arch": arch, "fpr": float(f), "tpr": float(t), "auc": float(auc_v)} for f, t in zip(fpr, tpr)]
    axes[1].plot([0, 1], [0, 1], color=GRID, lw=1)
    axes[1].set(title="Validation Sample ROC (Both Real Sources)", xlabel="FPR", ylabel="TPR")
    axes[1].legend(loc="lower right", fontsize=7.5)

    # Panel C: Confusion matrix for Full (or last arch) on Locked Test (sample level)
    target_arch = "full" if "full" in archs else archs[-1]
    te_p = run_dir / target_arch / "preds_test.csv"
    thr_p = run_dir / target_arch / "sample_thresholds.json"
    if te_p.exists() and thr_p.exists():
        df_te = pd.read_csv(te_p)
        thrs = json.loads(thr_p.read_text(encoding="utf-8"))
        col = "PROPOSED: Wombat-OA + weighted beam + log-prob fusion" if target_arch == "full" else f"single view, {target_arch}"
        thr = float(thrs.get(col, 0.5))
        g_te = df_te.groupby("group", sort=True).agg(y=("y", "first"), p=(col, "mean")).reset_index()
        cm = confusion_matrix(g_te["y"], (g_te["p"] >= thr).astype(int), labels=[0, 1])
        axes[2].imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
        for (r, c), v in np.ndenumerate(cm):
            axes[2].text(c, r, str(v), ha="center", va="center", fontsize=11, color=SURFACE if v > cm.max() * 0.55 else INK)
        axes[2].set_xticks([0, 1], ["Real", "Fake"]); axes[2].set_yticks([0, 1], ["Real (SDB)", "Fake (Orig)"])
        axes[2].set(title=f"Locked Test Confusion ({target_arch.upper()})", xlabel="Predicted", ylabel="True")
        axes[2].grid(False)
    fig.suptitle("Model Architecture & Shortcut Baseline Evaluation", y=1.03)
    _save(fig, out, "fig7_model_and_baseline_comparison", smp)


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

    _style()
    fig_training_curves(run_dir, archs, out_dir)
    if wa_dir.is_dir():
        fig_weight_distributions_and_norms(wa_dir, archs, out_dir)
        fig_convnext_adaptation_and_filters(wa_dir, archs, out_dir)
        fig_trainval_embeddings(wa_dir, archs, out_dir)
        fig_spatial_interpretability(wa_dir, out_dir)
        fig_gnn_topology_and_entropy(wa_dir, out_dir)
    if (run_dir / "journal_comparison_sample.csv").exists():
        fig_model_comparison_and_eval(run_dir, archs, out_dir)

    if a.tables_dir:
        tdir = Path(a.tables_dir)
        tdir = tdir if tdir.is_absolute() else ROOT / tdir
        tdir.mkdir(parents=True, exist_ok=True)
        for src in (
            run_dir / "journal_comparison_sample.csv",
            run_dir / "journal_comparison_image.csv",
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

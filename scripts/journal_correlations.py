"""Image-level feature and parameter diagnostics for the journal pipeline."""
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform


def paired(frame, title, stem, out, save, limit=18):
    # Original indices retained after selection and clustering.
    order = frame.std().sort_values(ascending=False, kind="stable")
    keys = order[order > 0].index[:limit]
    if len(keys) < 2:
        raise ValueError(f"{title} needs two varying dimensions")
    r = frame[keys].corr().to_numpy()
    d = np.clip(1 - r, 0, 2)
    keys = keys[leaves_list(linkage(squareform(d, checks=False), method="average"))]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    records = []
    for ax, method in zip(axes, ("pearson", "spearman")):
        corr = frame.corr(method=method)
        corr.to_csv(out / f"{stem}_{method}_all.csv.gz", index_label="variable")
        sub = corr.loc[keys, keys]
        records.append(sub.rename_axis("variable").reset_index().assign(method=method))
        ax.grid(False)
        im = ax.imshow(sub, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(keys)), keys, rotation=90, fontsize=8)
        ax.set_yticks(range(len(keys)), keys, fontsize=8)
        ax.set_title(method.title())
        for (i,j), value in np.ndenumerate(sub.values):
            ax.text(j,i,f"{value:.2f}",ha="center",va="center",
                    fontsize=6 if len(keys)>10 else 8,
                    color="white" if abs(value)>.63 else "#142234")
    fig.colorbar(im, ax=axes, shrink=.68, label="Correlation")
    fig.suptitle(f"{title}\n{len(keys)} of {frame.shape[1]} dimensions by SD, clustered by Pearson distance")
    save(fig, out, stem, pd.concat(records))


def diagnostics(run, wa, archs, out, save):
    stats = pd.read_csv(wa / "weight_layer_stats.csv")
    grams = {}
    with np.load(wa / "training_embeddings.npz") as z:
        mask = z["splits"] == "train"
        for arch in archs:
            name = arch.upper()
            key = arch + "_features"
            if key not in z:
                raise ValueError("Re-run analyze_weights.py to export pre-PCA features")
            x = pd.DataFrame(z[key][mask]).astype(float)
            if len(x)<3 or not np.isfinite(x.values).all():
                raise ValueError("Need finite embeddings for three or more training images")
            paired(x, f"{name} learned features | {len(x)} training images",
                   f"features_{arch}", out, save)
            centered = (x - x.mean()).values
            gram = centered @ centered.T
            grams[name] = gram.ravel()/np.linalg.norm(gram)
            rows = stats[stats.arch == arch]
            fields = ["n_params","mean","std","l2_norm","rms","max_abs","sparsity_1e3"]
            paired(rows[fields], f"{name} weight statistics | {len(rows)} tensors",
                   f"weights_{arch}", out, save)
            # Compare output filters within the same kernel, never unrelated tensors.
            with h5py.File(run / arch / rows.checkpoint.iloc[0], "r") as file:
                candidates = []
                def inspect(path, obj):
                    if (isinstance(obj,h5py.Dataset) and "optimizer" not in path
                            and obj.ndim in (2,4) and obj.shape[-1]>=3
                            and np.prod(obj.shape[:-1])>=4 and obj.shape[-1]<=512):
                        candidates.append(path)
                file.visititems(inspect)
                if candidates:
                    path = max(candidates, key=lambda p:file[p].size)
                    w = file[path][()]
                    paired(pd.DataFrame(w.reshape(-1,w.shape[-1])),
                           f"{name} filter weights | largest eligible kernel, {w.shape}",
                           f"filters_{arch}", out, save)
                    (out / f"filters_{arch}.txt").write_text(path, encoding="utf8")
    vectors = pd.DataFrame(grams)
    cka = vectors.T @ vectors
    fig, ax = plt.subplots(figsize=(5,4),layout="constrained")
    ax.grid(False)
    im = ax.imshow(cka,cmap="Blues",vmin=0,vmax=1)
    ax.set_xticks(range(len(cka)),cka.columns)
    ax.set_yticks(range(len(cka)),cka.index)
    for (i,j),v in np.ndenumerate(cka.values):
        ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v>.6 else "black")
    fig.colorbar(im,ax=ax,shrink=.8)
    ax.set_title(f"Linear CKA | {len(x)} shared training images")
    save(fig,out,"representation_cka",cka.rename_axis("model").reset_index())

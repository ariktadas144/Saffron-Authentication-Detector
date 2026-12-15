"""Analyze trained model weights, learned representations, and spatial attention on Train/Val data.

Produces quantitative weight diagnostics and interpretability artifacts strictly from
trained checkpoints (best.weights.h5 / final.weights.h5) and Training/Validation splits
(never using the locked test set):

    python scripts/analyze_weights.py --run runs/journal_split_v1

Outputs in <run>/weight_analysis/:
    weight_layer_stats.csv
    convnext_weight_delta.csv
    hafm_and_wombat_params.csv
    weight_distributions_sample.npz
    stem_filters.npz
    train_val_embeddings.npz
    spatial_interpretability.npz
    attention_stats_trainval.csv
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ROLES = {"test": 0, "val": 1, "train": 2}


def _module_from_weight_path(path: str) -> str:
    p = path.lower()
    if "convnext_tiny_stem" in p or "prestem" in p:
        return "convnext_stem"
    for stage in range(4):
        if f"stage_{stage}" in p:
            return f"convnext_stage_{stage}"
    if "convnext" in p or p.startswith("layer_normalization/"):
        return "convnext_norm"
    if "gat_0" in p:
        return "gnn_gat_0"
    if "gat_1" in p:
        return "gnn_gat_1"
    if "hafm" in p:
        return "hafm_fusion"
    if "head_cnn" in p:
        return "head_cnn"
    if "head_gnn" in p:
        return "head_gnn"
    if "head_hafm" in p:
        return "head_hafm"
    return "other"


def _matrix_spectrum(arr: np.ndarray) -> tuple[float, float]:
    """Return (top singular value, effective rank) for 2D/4D weight tensors."""
    if arr.ndim < 2 or min(arr.shape) < 2:
        return float("nan"), float("nan")
    mat = arr.reshape(-1, arr.shape[-1]) if arr.ndim > 2 else arr
    if min(mat.shape) < 2 or max(mat.shape) > 4096:
        return float("nan"), float("nan")
    s = np.linalg.svd(mat.astype(np.float64), compute_uv=False)
    s_sum = float(s.sum())
    if s_sum <= 0:
        return 0.0, 1.0
    p = s / s_sum
    p = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p * np.log(p))))
    return float(s[0]), eff_rank


def _load_cfg_and_model(arch_dir: Path, arch: str, sg, keras):
    raw = json.loads((arch_dir / "config.json").read_text(encoding="utf-8"))
    cfg = sg.Config(**{
        f.name: raw[f.name]
        for f in dataclasses.fields(sg.Config)
        if f.name in raw
    })
    cfg.arch = arch
    keras.utils.set_random_seed(cfg.seed)
    models = sg.build_models(cfg)
    ckpt = arch_dir / "best.weights.h5"
    if not ckpt.exists():
        ckpt = arch_dir / "final.weights.h5"
    models["model"].load_weights(str(ckpt))
    return cfg, models, ckpt


def _compute_gradcam_cnn(models, image_batch, tf) -> np.ndarray:
    """Compute spatial Grad-CAM heatmap on ConvNeXt feature map for the CNN head."""
    base = models["base"]
    head = models["heads"]["cnn"]
    inp_tensor = base.input
    fmap_model = tf.keras.Model(inp_tensor, base.output)
    gap = tf.keras.layers.GlobalAveragePooling2D()

    x = tf.convert_to_tensor(image_batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        fmap = fmap_model(x, training=False)
        tape.watch(fmap)
        pooled = gap(fmap)
        logit = head(pooled, training=False)[:, 0]
        # Explain the predicted-class evidence (positive logit -> fake, negative -> real)
        signed = tf.where(logit >= 0.0, logit, -logit)
        target = tf.reduce_sum(signed)
    grads = tape.gradient(target, fmap)  # (B, h, w, C)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * fmap, axis=-1))  # (B, h, w)
    cam_np = cam.numpy()
    out = np.zeros_like(cam_np)
    for i in range(len(cam_np)):
        m = cam_np[i].max()
        out[i] = cam_np[i] / m if m > 1e-8 else cam_np[i]
    return out


def _compute_gnn_attention(models, image_batch, cfg, tf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract gat_0 and gat_1 (B, N, N, heads) edge attention and incoming node centrality."""
    base = models["base"]
    fmap = base(tf.convert_to_tensor(image_batch, dtype=tf.float32), training=False)
    h, w, c = fmap.shape[1:]
    g = tf.reshape(fmap, (tf.shape(fmap)[0], h * w, c))
    layer0 = models["model"].get_layer("gat_0")
    att0 = layer0.compute_attention(g).numpy()  # (B, N, N, heads)
    g1 = layer0(g, training=False)
    if cfg.gnn_layers > 1:
        layer1 = models["model"].get_layer("gat_1")
        att1 = layer1.compute_attention(g1).numpy()
    else:
        att1 = att0
    # Node importance = incoming attention received from neighbours (averaged over heads & targets i)
    # att[b, i, j, h] is attention from target i to source j.
    centrality = att1.mean(axis=-1).mean(axis=1).reshape(-1, h, w)
    return att0, att1, centrality


def _select_stratified_samples(tv_df: pd.DataFrame, n_per_stratum: int = 2) -> pd.DataFrame:
    """Pick representative Train/Val samples from (Original Real, Saffron-DB Real, Original Fake)."""
    strata = [
        ("Original Real", (tv_df["source"] == "original") & (tv_df["label"] == 0)),
        ("Saffron-DB Real", (tv_df["source"] == "saffron_db") & (tv_df["label"] == 0)),
        ("Original Fake", (tv_df["source"] == "original") & (tv_df["label"] == 1)),
    ]
    chosen = []
    for sname, mask in strata:
        sub = tv_df[mask].sort_values(["fold", "group", "path"])
        # Prefer validation samples first, then train, one per group
        dedup = sub.drop_duplicates("group").head(n_per_stratum).copy()
        dedup["stratum"] = sname
        chosen.append(dedup)
    return pd.concat(chosen, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="Run directory containing cnn/, gnn/, full/")
    ap.add_argument("--manifest", default=None, help="Override manifest path")
    ap.add_argument("--max-attn-samples", type=int, default=90)
    a = ap.parse_args()

    import tensorflow as tf
    import keras
    import saffron_cnn_gnn as sg
    from manifest_paths import normalize_manifest_paths, normalize_manifest_path

    run_dir = Path(a.run)
    run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
    exp_cfg = json.loads((run_dir / "experiment_config.json").read_text(encoding="utf-8"))
    man_rel = a.manifest or exp_cfg["manifest"]
    man_path = Path(man_rel) if Path(man_rel).is_absolute() else ROOT / man_rel
    man = normalize_manifest_paths(pd.read_csv(man_path))
    if "source" not in man.columns:
        man["source"] = np.where(
            man["orig_split"].astype(str).str.startswith("saffron_db"), "saffron_db", "original"
        )
    if "split" not in man.columns:
        inv_roles = {v: k for k, v in ROLES.items()}
        man["split"] = man["fold"].map(inv_roles)

    tv_df = man[man["fold"].isin([ROLES["train"], ROLES["val"]])].reset_index(drop=True)
    out_dir = run_dir / "weight_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    archs = [arch for arch in exp_cfg.get("archs", ["cnn", "gnn", "full"]) if (run_dir / arch).is_dir()]
    if not archs:
        raise SystemExit(f"No trained architecture folders found under {run_dir}")

    layer_rows: list[dict] = []
    delta_rows: list[dict] = []
    hafm_rows: list[dict] = []
    dist_samples: dict[str, np.ndarray] = {}
    stem_filters: dict[str, np.ndarray] = {}
    embeddings_out: dict[str, np.ndarray] = {}

    # Build reference initial ConvNeXt-Tiny weights once for weight-adaptation measurement
    first_arch_cfg = json.loads((run_dir / archs[0] / "config.json").read_text(encoding="utf-8"))
    ref_cfg = sg.Config(
        img_size=first_arch_cfg["img_size"],
        imagenet=first_arch_cfg["imagenet"],
        seed=first_arch_cfg["seed"],
        arch="cnn",
    )
    keras.utils.set_random_seed(ref_cfg.seed)
    ref_models = sg.build_models(ref_cfg)
    init_base_weights = {w.path: w.numpy().copy() for w in ref_models["base"].weights}
    stem_w_key = next(k for k in init_base_weights if "convnext_tiny_stem_conv/kernel" in k)
    stem_filters["init"] = init_base_weights[stem_w_key]
    keras.backend.clear_session()

    rng = np.random.default_rng(42)

    # Prepare train/val tf.data loader once (for embeddings & attention stats)
    S = int(first_arch_cfg["img_size"])
    tv_paths = np.asarray([normalize_manifest_path(p) for p in tv_df["path"]], dtype=str)
    tv_ds = (
        tf.data.Dataset.from_tensor_slices(tv_paths)
        .map(lambda p: sg._load_image(p, S, False), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(int(first_arch_cfg.get("batch", 16)))
    )

    sample_df = _select_stratified_samples(tv_df, n_per_stratum=2)
    sample_imgs = np.stack([
        sg._load_image(normalize_manifest_path(p), S, False).numpy()
        for p in sample_df["path"]
    ], axis=0)

    # Stratified subset for train/val attention entropy statistics
    attn_sub = (
        tv_df.groupby(["source", "label"], sort=True)
        .head(max(1, a.max_attn_samples // 3))
        .reset_index(drop=True)
    )
    attn_imgs = np.stack([
        sg._load_image(normalize_manifest_path(p), S, False).numpy()
        for p in attn_sub["path"]
    ], axis=0)

    interp_arrays: dict[str, np.ndarray] = {
        "images_uint8": np.clip(sample_imgs, 0, 255).astype(np.uint8),
        "paths": sample_df["path"].to_numpy(dtype=str),
        "strata": sample_df["stratum"].to_numpy(dtype=str),
        "labels": sample_df["label"].to_numpy(dtype=int),
        "splits": sample_df["split"].to_numpy(dtype=str),
    }
    attn_stat_rows: list[dict] = []

    for arch in archs:
        arch_dir = run_dir / arch
        cfg, models, ckpt = _load_cfg_and_model(arch_dir, arch, sg, keras)
        model = models["model"]

        # 1. Layer-wise weight statistics + sampled distributions
        mod_samples: dict[str, list[np.ndarray]] = {}
        for w in model.weights:
            arr = w.numpy()
            mod = _module_from_weight_path(w.path)
            flat = arr.ravel()
            sigma1, eff_rank = _matrix_spectrum(arr)
            layer_rows.append({
                "arch": arch,
                "checkpoint": ckpt.name,
                "module": mod,
                "weight_path": w.path,
                "shape": "x".join(str(d) for d in arr.shape),
                "n_params": int(arr.size),
                "mean": float(flat.mean()),
                "std": float(flat.std()),
                "l2_norm": float(np.linalg.norm(flat)),
                "rms": float(np.sqrt(np.mean(flat ** 2))),
                "max_abs": float(np.max(np.abs(flat))),
                "sparsity_1e3": float(np.mean(np.abs(flat) < 1e-3)),
                "spectral_sigma1": sigma1,
                "effective_rank": eff_rank,
            })
            if arr.ndim >= 2:
                mod_samples.setdefault(mod, []).append(flat)

        for mod, chunks in mod_samples.items():
            vec = np.concatenate(chunks)
            if len(vec) > 4000:
                idx = rng.choice(len(vec), size=4000, replace=False)
                vec = vec[idx]
            dist_samples[f"{arch}__{mod}"] = vec.astype(np.float32)

        # 2. ConvNeXt stage-wise adaptation vs initialization
        trained_base = {w.path: w.numpy() for w in models["base"].weights}
        if stem_w_key in trained_base:
            stem_filters[arch] = trained_base[stem_w_key]
        stage_diffs: dict[str, list[tuple[float, float]]] = {}
        for wpath, w_tr in trained_base.items():
            if wpath not in init_base_weights:
                continue
            w_in = init_base_weights[wpath]
            mod = _module_from_weight_path(wpath)
            d_sq = float(np.sum((w_tr - w_in) ** 2))
            i_sq = float(np.sum(w_in ** 2))
            stage_diffs.setdefault(mod, []).append((d_sq, i_sq))
        for mod, pairs in sorted(stage_diffs.items()):
            tot_d = float(np.sqrt(sum(d for d, _ in pairs)))
            tot_i = float(np.sqrt(sum(i for _, i in pairs)))
            delta_rows.append({
                "arch": arch,
                "module": mod,
                "delta_l2": tot_d,
                "init_l2": tot_i,
                "relative_delta": tot_d / max(tot_i, 1e-12),
            })

        # 3. HAFM & Wombat learned parameters
        wombat_p = arch_dir / "wombat_params.json"
        wombat = json.loads(wombat_p.read_text(encoding="utf-8")) if wombat_p.exists() else {}
        if arch == "full":
            hafm_layer = model.get_layer("hafm")
            alpha_raw = float(hafm_layer.alpha_raw.numpy())
            alpha_val = float(1.0 / (1.0 + np.exp(-alpha_raw)))
            gate_k = hafm_layer.gate.kernel.numpy()
            hafm_rows.append({
                "arch": arch,
                "alpha_raw": alpha_raw,
                "hafm_alpha_cnn_weight": alpha_val,
                "hafm_gnn_weight": 1.0 - alpha_val,
                "hafm_gate_l2": float(np.linalg.norm(gate_k)),
                "wombat_a_cnn": float(wombat["a"][0]) if "a" in wombat else np.nan,
                "wombat_a_gnn": float(wombat["a"][1]) if "a" in wombat else np.nan,
                "wombat_a_hafm": float(wombat["a"][2]) if "a" in wombat else np.nan,
                "wombat_tau_cnn": float(wombat["tau"][0]) if "tau" in wombat else np.nan,
                "wombat_tau_gnn": float(wombat["tau"][1]) if "tau" in wombat else np.nan,
                "wombat_tau_hafm": float(wombat["tau"][2]) if "tau" in wombat else np.nan,
                "wombat_beta": float(wombat.get("beta", np.nan)),
                "wombat_gamma": float(wombat.get("gamma", np.nan)),
                "wombat_kappa": float(wombat.get("kappa", np.nan)),
                "wombat_theta": float(wombat.get("theta", np.nan)),
            })
        else:
            hafm_rows.append({
                "arch": arch,
                "alpha_raw": np.nan,
                "hafm_alpha_cnn_weight": np.nan,
                "hafm_gnn_weight": np.nan,
                "hafm_gate_l2": np.nan,
                "wombat_a_cnn": float(wombat["a"][0]) if arch == "cnn" and "a" in wombat else np.nan,
                "wombat_a_gnn": float(wombat["a"][0]) if arch == "gnn" and "a" in wombat else np.nan,
                "wombat_a_hafm": np.nan,
                "wombat_tau_cnn": float(wombat["tau"][0]) if arch == "cnn" and "tau" in wombat else np.nan,
                "wombat_tau_gnn": float(wombat["tau"][0]) if arch == "gnn" and "tau" in wombat else np.nan,
                "wombat_tau_hafm": np.nan,
                "wombat_beta": float(wombat.get("beta", np.nan)),
                "wombat_gamma": float(wombat.get("gamma", np.nan)),
                "wombat_kappa": float(wombat.get("kappa", np.nan)),
                "wombat_theta": float(wombat.get("theta", np.nan)),
            })

        # 4. Fine-tuned Train+Val Embeddings + Train-fitted 2D PCA
        feats_batches = []
        primary_key = "hafm" if arch == "full" else arch
        for batch_x in tv_ds:
            out_f = models["trunk"](batch_x, training=False)
            feats_batches.append(out_f[primary_key].numpy())
        emb = np.concatenate(feats_batches, axis=0).astype(np.float32)
        embeddings_out[f"{arch}_features"] = emb
        train_mask = tv_df["split"].to_numpy() == "train"
        scaler = StandardScaler().fit(emb[train_mask])
        pca = PCA(n_components=2, random_state=42).fit(scaler.transform(emb[train_mask]))
        xy = pca.transform(scaler.transform(emb)).astype(np.float32)
        embeddings_out[f"{arch}_pca2d"] = xy
        embeddings_out[f"{arch}_explained_var"] = pca.explained_variance_ratio_.astype(np.float32)

        # 5. Spatial & Graph Interpretability on stratified train/val samples
        if arch == "cnn":
            interp_arrays["cnn_gradcam"] = _compute_gradcam_cnn(models, sample_imgs, tf).astype(np.float32)
        elif arch == "gnn":
            att0, att1, cent = _compute_gnn_attention(models, sample_imgs, cfg, tf)
            interp_arrays["gnn_att0"] = att0.astype(np.float32)
            interp_arrays["gnn_att1"] = att1.astype(np.float32)
            interp_arrays["gnn_centrality"] = cent.astype(np.float32)
            _, att1_sub, _ = _compute_gnn_attention(models, attn_imgs, cfg, tf)
            # Mean entropy across target nodes & heads
            p_att = np.clip(att1_sub, 1e-12, 1.0)
            ent = -np.sum(p_att * np.log(p_att), axis=2).mean(axis=(1, 2))
            for idx_row, row in attn_sub.iterrows():
                attn_stat_rows.append({
                    "arch": "gnn",
                    "metric": "gat1_edge_entropy",
                    "value": float(ent[idx_row]),
                    "source": row["source"],
                    "label": int(row["label"]),
                    "split": row["split"],
                    "group": row["group"],
                })
        elif arch == "full":
            h_grid, w_grid = models["grid"]
            att_hafm = models["attn_model"](tf.convert_to_tensor(sample_imgs, dtype=tf.float32), training=False).numpy()
            interp_arrays["hafm_attention"] = att_hafm.reshape(-1, h_grid, w_grid).astype(np.float32)
            att_sub = models["attn_model"](tf.convert_to_tensor(attn_imgs, dtype=tf.float32), training=False).numpy()
            p_sub = np.clip(att_sub, 1e-12, 1.0)
            ent_sub = -np.sum(p_sub * np.log(p_sub), axis=1)
            peak_sub = att_sub.max(axis=1)
            for idx_row, row in attn_sub.iterrows():
                attn_stat_rows.append({
                    "arch": "full",
                    "metric": "hafm_spatial_entropy",
                    "value": float(ent_sub[idx_row]),
                    "source": row["source"],
                    "label": int(row["label"]),
                    "split": row["split"],
                    "group": row["group"],
                })
                attn_stat_rows.append({
                    "arch": "full",
                    "metric": "hafm_peak_weight",
                    "value": float(peak_sub[idx_row]),
                    "source": row["source"],
                    "label": int(row["label"]),
                    "split": row["split"],
                    "group": row["group"],
                })

        keras.backend.clear_session()

    embeddings_out["labels"] = tv_df["label"].to_numpy(dtype=int)
    embeddings_out["sources"] = tv_df["source"].to_numpy(dtype=str)
    embeddings_out["splits"] = tv_df["split"].to_numpy(dtype=str)
    embeddings_out["groups"] = tv_df["group"].to_numpy(dtype=str)
    embeddings_out["paths"] = tv_df["path"].to_numpy(dtype=str)

    pd.DataFrame(layer_rows).to_csv(out_dir / "weight_layer_stats.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(out_dir / "convnext_weight_delta.csv", index=False)
    pd.DataFrame(hafm_rows).to_csv(out_dir / "hafm_and_wombat_params.csv", index=False)
    pd.DataFrame(attn_stat_rows).to_csv(out_dir / "attention_stats_trainval.csv", index=False)
    np.savez_compressed(out_dir / "weight_distributions_sample.npz", **dist_samples)
    np.savez_compressed(out_dir / "stem_filters.npz", **stem_filters)
    np.savez_compressed(out_dir / "train_val_embeddings.npz", **embeddings_out)
    np.savez_compressed(out_dir / "spatial_interpretability.npz", **interp_arrays)
    print(f"Saved weight and training-representation analysis to {out_dir}")


if __name__ == "__main__":
    main()

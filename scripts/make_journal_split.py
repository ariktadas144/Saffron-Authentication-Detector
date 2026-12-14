"""Build the restructured Train / Validation / Test split combining Original + Saffron-DB.

Split specification (group-level, zero group leakage across splits):
- Train + Validation pool:
    * Real (Original):   ALL 171 images (31 groups)
    * Real (Saffron-DB): 200 images (grouped by look-alike pairs)
    * Fake (Original):   120 images (24 groups x 5 shots)
- Validation (`fold = 1`): 20% of Train + Validation groups, stratified by (source, label).
- Train      (`fold = 2`): remaining 80% of Train + Validation groups.
- Test       (`fold = 0`): locked test set:
    * Real (Saffron-DB): 118 images (grouped by look-alike pairs)
    * Fake (Original):    20 images (4 groups x 5 shots)

Role encoding (`fold = 0` test, `fold = 1` val, `fold = 2` train) matches
`scripts/session_holdout_cv.py` and `saffron_cnn_gnn.run_fold(..., fold=0, n_folds=3)`.

Run from the repository root:
    python scripts/make_journal_split.py
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.make_sdb_manifests import (
    REGIONS,
    assign_groups,
    list_originals,
    save_resized,
)

ROLES = {"test": 0, "val": 1, "train": 2}
TEST_SDB_REAL_IMAGES = 118
TEST_ORIG_FAKE_IMAGES = 20
TRAINVAL_SDB_REAL_IMAGES = 200
TRAINVAL_ORIG_REAL_IMAGES = 171
TRAINVAL_ORIG_FAKE_IMAGES = 120


def _select_exact_image_count_groups(
    group_df: pd.DataFrame,
    target_images: int,
    rng: np.random.Generator,
) -> set[str]:
    """Select groups without splitting any group to hit `target_images` exactly.

    Stratifies across `region` where present using proportional quotas, then
    adjusts with singleton groups (size == 1) so the exact image count holds.
    """
    if target_images == 0:
        return set()
    if int(group_df["n_images"].sum()) < target_images:
        raise ValueError(
            f"Requested {target_images} images, but only {int(group_df['n_images'].sum())} available"
        )

    selected: set[str] = set()
    # Proportional stratified selection across regions first.
    if "region" in group_df.columns and group_df["region"].nunique() > 1:
        total_imgs = int(group_df["n_images"].sum())
        for _, part in group_df.groupby("region", sort=True):
            quota = round(target_images * int(part["n_images"].sum()) / total_imgs)
            candidates = part.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1)))
            running = 0
            for row in candidates.itertuples(index=False):
                if running + row.n_images <= quota and (
                    sum(group_df.set_index("group").loc[list(selected), "n_images"]) + row.n_images
                    <= target_images
                ):
                    selected.add(row.group)
                    running += row.n_images
    else:
        candidates = group_df.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1)))
        running = 0
        for row in candidates.itertuples(index=False):
            if running + row.n_images <= target_images:
                selected.add(row.group)
                running += row.n_images

    sizes = group_df.set_index("group")["n_images"].to_dict()
    current = sum(sizes[g] for g in selected)

    # Top up or trim using remaining/selected groups (preferring singletons if needed).
    if current < target_images:
        remaining = [g for g in group_df["group"].tolist() if g not in selected]
        rng.shuffle(remaining)
        # Prefer larger groups first only if difference > 1, else singletons
        for g in sorted(remaining, key=lambda x: sizes[x] != 1):
            if current + sizes[g] <= target_images:
                selected.add(g)
                current += sizes[g]
            if current == target_images:
                break

    if current > target_images:
        chosen = list(selected)
        rng.shuffle(chosen)
        for g in sorted(chosen, key=lambda x: sizes[x] != 1):
            if current - sizes[g] >= target_images:
                selected.remove(g)
                current -= sizes[g]
            if current == target_images:
                break

    if current != target_images:
        raise RuntimeError(
            f"Could not match exact image count {target_images} at group level (got {current})"
        )
    return selected


def build_journal_split_manifest(
    ours: pd.DataFrame,
    sdb_rows: pd.DataFrame,
    seed: int = 42,
    val_frac: float = 0.2,
) -> pd.DataFrame:
    """Construct the restructured train / val / test manifest at physical-sample group level."""
    rng = np.random.default_rng(seed)

    ours = ours.copy()
    ours["source"] = "original"
    sdb_rows = sdb_rows.copy()
    sdb_rows["source"] = "saffron_db"

    # 1. Test Original Fake: 20 images (4 groups of 5)
    orig_fake_groups = (
        ours[ours["label"] == 1]
        .groupby("group", sort=True)
        .agg(n_images=("path", "size"))
        .reset_index()
    )
    test_orig_fake_groups = _select_exact_image_count_groups(
        orig_fake_groups, TEST_ORIG_FAKE_IMAGES, rng
    )

    # 2. Test Saffron-DB Real: 118 images
    sdb_groups = (
        sdb_rows.groupby("group", sort=True)
        .agg(n_images=("path", "size"), region=("orig_split", "first"))
        .reset_index()
    )
    test_sdb_groups = _select_exact_image_count_groups(
        sdb_groups, TEST_SDB_REAL_IMAGES, rng
    )

    test_groups = test_orig_fake_groups | test_sdb_groups

    # 3. Train+Val pool: remaining groups, stratified by (source, label)
    combined = pd.concat([ours, sdb_rows], ignore_index=True)
    pool = combined[~combined["group"].isin(test_groups)].copy()

    val_groups: set[str] = set()
    pool_group_meta = (
        pool.groupby("group", sort=True)
        .agg(source=("source", "first"), label=("label", "first"))
        .reset_index()
    )
    for (_, _), part in pool_group_meta.groupby(["source", "label"], sort=True):
        names = sorted(part["group"].tolist())
        n_val = max(1, int(round(val_frac * len(names))))
        if len(names) - n_val < 1:
            raise ValueError("Not enough groups in stratum to split train and validation")
        chosen = rng.choice(names, size=n_val, replace=False)
        val_groups |= set(chosen.tolist())

    train_groups = set(pool_group_meta["group"]) - val_groups

    assert not (test_groups & val_groups)
    assert not (test_groups & train_groups)
    assert not (val_groups & train_groups)

    role_map = {
        **{g: ROLES["test"] for g in test_groups},
        **{g: ROLES["val"] for g in val_groups},
        **{g: ROLES["train"] for g in train_groups},
    }
    split_name_map = {
        **{g: "test" for g in test_groups},
        **{g: "val" for g in val_groups},
        **{g: "train" for g in train_groups},
    }

    combined["fold"] = combined["group"].map(role_map).astype(int)
    combined["split"] = combined["group"].map(split_name_map)

    # Verify exact user constraints
    tv = combined[combined["fold"].isin([ROLES["train"], ROLES["val"]])]
    te = combined[combined["fold"] == ROLES["test"]]
    assert int(((tv["source"] == "original") & (tv["label"] == 0)).sum()) == TRAINVAL_ORIG_REAL_IMAGES
    assert int(((tv["source"] == "saffron_db") & (tv["label"] == 0)).sum()) == TRAINVAL_SDB_REAL_IMAGES
    assert int(((tv["source"] == "original") & (tv["label"] == 1)).sum()) == TRAINVAL_ORIG_FAKE_IMAGES
    assert int(((te["source"] == "saffron_db") & (te["label"] == 0)).sum()) == TEST_SDB_REAL_IMAGES
    assert int(((te["source"] == "original") & (te["label"] == 1)).sum()) == TEST_ORIG_FAKE_IMAGES
    assert int(((te["source"] == "original") & (te["label"] == 0)).sum()) == 0
    assert combined.groupby("group")["fold"].nunique().max() == 1

    return combined


def summarize_split(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split_name in ("train", "val", "test"):
        part = manifest[manifest["split"] == split_name]
        for (source, cls), sub in part.groupby(["source", "cls"], sort=True):
            rows.append({
                "split": split_name,
                "fold": int(sub["fold"].iloc[0]),
                "source": source,
                "class": cls,
                "n_images": int(len(sub)),
                "n_groups": int(sub["group"].nunique()),
            })
        rows.append({
            "split": split_name,
            "fold": ROLES[split_name],
            "source": "ALL",
            "class": "ALL",
            "n_images": int(len(part)),
            "n_groups": int(part["group"].nunique()),
        })
    return pd.DataFrame(rows)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdb-root", default="external_data/saffron_db/real")
    ap.add_argument("--pairs", default="runs/saffron_db_inspect_v1/near_duplicate_originals.csv")
    ap.add_argument("--pair-corr", type=float, default=0.98)
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--audit", default="data/audit_exif.csv")
    ap.add_argument("--images-out", default="external_data/saffron_db_768")
    ap.add_argument("--out", default="external_data/manifests")
    ap.add_argument("--short-side", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.2)
    a = ap.parse_args()

    from scripts.audit_shortcuts import add_feature_columns, audit_manifest

    ours = pd.read_csv(ROOT / a.manifest)
    audit_ours = pd.read_csv(ROOT / a.audit)
    if not audit_ours[["path", "group"]].equals(ours[["path", "group"]]):
        raise SystemExit(f"{a.audit} is not row-aligned with {a.manifest}")

    sdb_root = ROOT / a.sdb_root
    sdb_trainonly_p = ROOT / a.out / "manifest_sdb_trainonly.csv"
    sdb_holdout_p = ROOT / a.out / "manifest_sdb_holdout.csv"

    if sdb_root.is_dir() and (ROOT / a.pairs).is_file():
        sdb = list_originals(sdb_root)
        pairs = pd.read_csv(ROOT / a.pairs)
        pairs = pairs[pairs["corr"] >= a.pair_corr]
        to_key = lambda s: s.map(lambda p: next(r for r in REGIONS if r in p.upper()) + "/" + Path(p).stem)  # noqa: E731
        sdb["group"] = assign_groups(sdb, pd.DataFrame({"a": to_key(pairs.a), "b": to_key(pairs.b)}))

        images_out = ROOT / a.images_out
        rel = []
        for row in sdb.itertuples():
            dst = images_out / row.region / f"{row.stem}.jpg"
            if not dst.exists():
                save_resized(row.src, dst, a.short_side)
            rel.append(dst.relative_to(ROOT).as_posix())

        sdb_rows = pd.DataFrame({
            "path": rel,
            "label": 0,
            "cls": "real",
            "type": float("nan"),
            "sample": sdb.stem,
            "shot": 1,
            "orig_split": "saffron_db_" + sdb.region.str.lower(),
            "group": sdb.group,
            "fold": 0,
            "orig_path": rel,
        })[list(ours.columns)]
    elif sdb_trainonly_p.is_file() and sdb_holdout_p.is_file():
        # Colab / sdb_colab_upload.zip fallback: reconstruct the 318 SDB rows & look-alike groups
        tr_sdb = pd.read_csv(sdb_trainonly_p)
        tr_sdb = tr_sdb[tr_sdb["orig_split"].astype(str).str.startswith("saffron_db_")]
        ho_sdb = pd.read_csv(sdb_holdout_p)
        sdb_rows = (
            pd.concat([tr_sdb, ho_sdb], ignore_index=True)
            .sort_values(["orig_split", "sample", "path"])
            .reset_index(drop=True)
        )[list(ours.columns)]
    else:
        raise SystemExit(
            f"Neither {sdb_root} nor ({sdb_trainonly_p}, {sdb_holdout_p}) found."
        )

    combined = build_journal_split_manifest(ours, sdb_rows, seed=a.seed, val_frac=a.val_frac)
    summary = summarize_split(combined)

    # Build row-aligned audit table for all 629 images (preserving original audit rows + auditing SDB)
    audit_sdb = add_feature_columns(audit_manifest(sdb_rows, ROOT))
    audit_ours_aligned = audit_ours.copy()
    audit_combined = pd.concat([audit_ours_aligned, audit_sdb], ignore_index=True)
    audit_combined["fold"] = combined["fold"].to_numpy()
    audit_combined["source"] = combined["source"].to_numpy()
    audit_combined["split"] = combined["split"].to_numpy()
    assert audit_combined[["path", "group"]].equals(combined[["path", "group"]])

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    manifest_out = out / "manifest_journal_split.csv"
    audit_out = out / "audit_journal_split.csv"
    summary_out = out / "journal_split_summary.csv"

    # Keep standard manifest columns plus source/split for downstream provenance
    combined.to_csv(manifest_out, index=False)
    audit_combined.to_csv(audit_out, index=False)
    summary.to_csv(summary_out, index=False)

    print("=== Journal Split Summary ===")
    print(summary.to_string(index=False))
    for p in (manifest_out, audit_out, summary_out):
        print(f"wrote {p.relative_to(ROOT).as_posix()} (sha256: {sha256_file(p)[:16]}...)")


if __name__ == "__main__":
    main()

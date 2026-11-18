"""Add Saffron-DB (Mendeley hm6jfgvwsm v3, genuine saffron only) to the CV manifest as TRAIN-ONLY rows.

Run from the repository root:
    python scripts/make_sdb_manifests.py
    python scripts/make_sdb_manifests.py --holdout-region TALIOUINE   # leave-one-region-out: files named sdb_loro_<region>

Writes (all under external_data/, which is not tracked):
    saffron_db_768/<REGION>/<stem>.jpg   originals, EXIF rotation applied, short side 768 px, EXIF kept
    manifests/manifest_sdb_trainonly.csv  the 311 project rows unchanged + Saffron-DB train rows with fold = -1
    manifests/audit_sdb_trainonly.csv     row-aligned audit table for run_cv.py --audit
    manifests/manifest_sdb_holdout.csv    Saffron-DB specimens never used for training (false-alarm test)

fold = -1 is never a test or validation fold, so run_fold() puts those rows in training for every fold.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

REGIONS = ("MEKNES", "AZILAL", "TALIOUINE")
TRAIN_ONLY_FOLD = -1


def list_originals(sdb_root: Path) -> pd.DataFrame:
    """One row per original JPG; augmented and RAW files are ignored."""
    rows = []
    for path in sorted(sdb_root.rglob("*_original_jpg/*")):
        if path.suffix.lower() in (".jpg", ".jpeg"):
            region = next(r for r in REGIONS if r in path.as_posix().upper())
            rows.append({"src": path, "region": region, "stem": path.stem})
    return pd.DataFrame(rows)


def assign_groups(originals: pd.DataFrame, pairs: pd.DataFrame) -> pd.Series:
    """One group per specimen; specimens linked by a look-alike pair share a group (union-find)."""
    key = (originals.region + "/" + originals.stem).tolist()
    parent = {k: k for k in key}

    def find(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b in zip(pairs.a, pairs.b):
        parent[find(a)] = find(b)
    roots = sorted({find(k) for k in key})
    ids = {r: f"SDB{i:03d}" for i, r in enumerate(roots)}
    return pd.Series([ids[find(k)] for k in key], index=originals.index)


def split_holdout(frame: pd.DataFrame, seed: int) -> pd.Series:
    """True for about 20% of groups, stratified by region, never splitting a group."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    _, held = next(cv.split(frame, frame.region, frame.group))
    mask = pd.Series(False, index=frame.index)
    mask.iloc[held] = True
    return mask


def holdout_mask(frame: pd.DataFrame, seed: int, region: str | None = None) -> pd.Series:
    """Held-out rows: one whole region (leave-one-region-out) or a random 20% of groups."""
    return frame.region.eq(region) if region else split_holdout(frame, seed)


def save_resized(src: Path, dst: Path, short_side: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")  # also drops the orientation tag
        scale = short_side / min(image.size)
        if scale < 1:
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
        image.save(dst, "JPEG", quality=95, exif=image.getexif().tobytes())


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdb-root", default="external_data/saffron_db/real")
    ap.add_argument("--pairs", default="runs/saffron_db_inspect_v1/near_duplicate_originals.csv")
    ap.add_argument("--pair-corr", type=float, default=0.98)
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--folds", default="data/manifest_folds.csv")
    ap.add_argument("--audit", default="data/audit_exif.csv")
    ap.add_argument("--images-out", default="external_data/saffron_db_768")
    ap.add_argument("--out", default="external_data/manifests")
    ap.add_argument("--short-side", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout-region", choices=REGIONS, default=None,
                    help="hold out this whole region instead of a random 20%% of groups")
    a = ap.parse_args()
    tag = f"sdb_loro_{a.holdout_region.lower()}" if a.holdout_region else "sdb"

    from scripts.audit_shortcuts import add_feature_columns, audit_manifest

    ours = pd.read_csv(a.manifest)
    pinned = pd.read_csv(a.folds)
    if not ours[["path", "group", "fold"]].equals(pinned[["path", "group", "fold"]]):
        raise SystemExit(f"{a.manifest} does not match the pinned folds in {a.folds}")
    audit = pd.read_csv(a.audit)
    if not audit[["path", "group"]].equals(ours[["path", "group"]]):
        raise SystemExit(f"{a.audit} is not row-aligned with {a.manifest}")
    audit["fold"] = ours["fold"].to_numpy()  # the fold column stored in audit_exif.csv is stale

    sdb = list_originals(Path(a.sdb_root))
    pairs = pd.read_csv(a.pairs)
    pairs = pairs[pairs["corr"] >= a.pair_corr]
    to_key = lambda s: s.map(lambda p: next(r for r in REGIONS if r in p.upper()) + "/" + Path(p).stem)  # noqa: E731
    sdb["group"] = assign_groups(sdb, pd.DataFrame({"a": to_key(pairs.a), "b": to_key(pairs.b)}))
    sdb["held_out"] = holdout_mask(sdb, a.seed, a.holdout_region)

    images_out = Path(a.images_out)
    rel = []
    for row in sdb.itertuples():
        dst = images_out / row.region / f"{row.stem}.jpg"
        if not dst.exists():
            save_resized(row.src, dst, a.short_side)
        rel.append(dst.as_posix())
    rows = pd.DataFrame({
        "path": rel, "label": 0, "cls": "real", "type": float("nan"), "sample": sdb.stem, "shot": 1,
        "orig_split": "saffron_db_" + sdb.region.str.lower(), "group": sdb.group,
        "fold": TRAIN_ONLY_FOLD, "orig_path": rel,  # audit features describe the resized copy the model sees
    })[list(ours.columns)]
    train, held = rows[~sdb.held_out.to_numpy()], rows[sdb.held_out.to_numpy()].assign(fold=0)
    assert not set(train.group) & set(held.group) and not set(rows.group) & set(ours.group)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    combined = pd.concat([ours, train], ignore_index=True)
    combined_audit = pd.concat([audit, add_feature_columns(audit_manifest(train, ROOT))], ignore_index=True)
    assert combined_audit[["path", "group"]].equals(combined[["path", "group"]])
    files = {f"manifest_{tag}_trainonly.csv": combined, f"audit_{tag}_trainonly.csv": combined_audit,
             f"manifest_{tag}_holdout.csv": held}
    for name, frame in files.items():
        frame.to_csv(out / name, index=False)

    for name, part in (("train-only", train), ("held-out", held)):
        regions = part.orig_split.str.replace("saffron_db_", "").value_counts().sort_index().to_dict()
        print(f"Saffron-DB {name}: {len(part)} images / {part.group.nunique()} groups {regions}")
    written = pd.read_csv(out / f"manifest_{tag}_trainonly.csv").iloc[:len(ours)]  # re-read: concat changes dtypes in memory
    print(f"combined manifest: {len(combined)} rows; project rows unchanged: {written.equals(ours)}")
    for name in files:
        print(f"sha256 {name}: {sha256_file(out / name)}")


if __name__ == "__main__":
    main()

"""Manifest loading, validation and leakage checks."""
from __future__ import annotations
import os
from pathlib import Path
import pandas as pd

REQUIRED = ["filename", "source", "vehicle_type", "caged", "platform", "angle", "split"]
TRUE = {"1", "true", "yes", "y", "caged", "screen"}


class DataError(ValueError):
    pass


def load_manifest(cfg: dict, data_root: str | Path, log=print) -> pd.DataFrame:
    dc = cfg["data"]; root = Path(data_root)
    raw = pd.read_csv(root / dc["manifest"])
    cols = {k: v for k, v in dc["columns"].items() if v}
    for opt in ["screen_type", "origin"]:
        if opt in cols and cols[opt] not in raw.columns:
            log(f"note: optional column '{cols[opt]}' not in manifest")
            cols.pop(opt)
    missing = [cols[k] for k in REQUIRED if cols[k] not in raw.columns]
    if missing:
        raise DataError(f"Manifest lacks columns {missing}. Found {list(raw.columns)}. Fix data.columns in config.yaml.")

    df = raw.rename(columns={v: k for k, v in cols.items()})[list(cols)].copy()
    df["caged"] = df["caged"].map(lambda x: str(x).strip().lower() in TRUE)
    df["vehicle_type"] = df["vehicle_type"].astype(str).str.strip().str.lower()
    df["y"] = df["vehicle_type"].isin({t.lower() for t in dc["tank_labels"]}).astype(int)  # 1 = tank
    inv = {v: k for k, v in dc["split_names"].items()}
    df["split"] = df["split"].astype(str).str.strip().map(inv)
    if df["split"].isna().any():
        raise DataError(f"Unknown split labels: {raw.loc[df['split'].isna(), cols['split']].unique().tolist()}")
    df["source"] = df["source"].astype(str).str.strip()
    for c in ["platform", "angle"]:
        df[c] = df[c].astype(str).str.strip().str.lower()
    if "origin" in df:
        df["origin"] = df["origin"].fillna("").astype(str).str.strip().str.lower()
    if "screen_type" in df:
        df["screen_type"] = df["screen_type"].fillna("").astype(str).str.strip().str.lower()
    df["path"] = df["filename"].map(lambda f: str(root / f))

    gone = df[~df["path"].map(os.path.exists)]
    if len(gone):
        raise DataError(f"{len(gone)} image files missing, e.g. {gone['path'].head(3).tolist()}")

    # Optional: restrict the caged evaluation to particular screen types (e.g. hedgehog only)
    wanted = dc.get("screen_types")
    if wanted:
        if "screen_type" not in df:
            raise DataError("data.screen_types is set but the manifest has no screen_type column.")
        wanted = {w.lower() for w in wanted}
        drop = df.split.isin(["test_caged", "caged_ref"]) & ~df.screen_type.isin(wanted)
        log(f"screen_types={sorted(wanted)}: dropping {int(drop.sum())} caged test/ref rows of other types")
        df = df[~drop]

    return df.reset_index(drop=True)


def overlap(df, a, b):
    return sorted(set(df[df.split.isin(a)].source) & set(df[df.split.isin(b)].source))


def check(df: pd.DataFrame, log=print) -> dict:
    """Split sanity + source leakage. Raises on the one leak that would invalidate the main result."""
    report = {"warnings": []}
    w = df[df.split.isin(["train", "val", "test_clean"]) & df.caged]
    if len(w): report["warnings"].append(f"{len(w)} caged images in clean splits: {w.filename.tolist()[:5]}")
    w = df[df.split.isin(["test_caged", "caged_ref"]) & ~df.caged]
    if len(w): report["warnings"].append(f"{len(w)} uncaged images in caged splits: {w.filename.tolist()[:5]}")
    for s in ["train", "test_clean", "test_caged"]:
        d = df[df.split == s]
        if len(d) == 0:
            raise DataError(f"split '{s}' is empty")
        if d.y.nunique() < 2:
            report["warnings"].append(f"split '{s}' has only one class — balanced accuracy degenerates to accuracy")
    leaks = {
        "test_caged~train/val/caged_ref": overlap(df, ["test_caged"], ["train", "val", "caged_ref"]),
        "test_clean~train/val": overlap(df, ["test_clean"], ["train", "val"]),
    }
    report["leaks"] = leaks
    for k, v in leaks.items():
        log(("LEAK " if v else "ok   ") + k + (f": {v}" if v else ""))
    for m in report["warnings"]:
        log("WARNING: " + m)
    if leaks["test_caged~train/val/caged_ref"]:
        raise DataError("Caged test shares sources with the training pool — 'unseen footage' would be false.")
    report["counts"] = (df.groupby(["split", "y"]).size().unstack(fill_value=0)
                        .rename(columns={0: "not_tank", 1: "tank"}).to_dict("index"))
    return report

"""Build manifest.csv (cageshift schema) from annotations.xlsx and fix the readiness problems found on 2026-12-03.

Colab:
    !python /content/cageshift/scripts/build_manifest.py \
        "/content/drive/MyDrive/Week9/capstone_folders/capstone"        # folder holding annotations.xlsx + frames/

What it does, in order:
  1. Joins the 'annotations' tab to the 'videos' tab -> source = normalised URL, platform = drone/ground.
     Optional 'group' column on the videos tab overrides the URL (split a gallery or compilation into
     independent stills; merge different URLs of the same footage). Blank = use URL.
  2. Finds each image under frames/ or frames/frames/; tolerates name drift (v24_t006 -> v24_006.jpg) by vNN_ prefix.
  3. Drops rows with no image file and rows whose filename is duplicated in Drive.
  4. Keeps SAM rows (not_tank). Set DROP_SAM_FROM_TEST_CAGED=True to drop them from test_caged.
  5. Leakage repair, per source URL that appears in test_caged:
       clean rows of that URL in train/val -> test_clean     caged rows in sd_ref -> test_caged
  6. Writes manifest.csv next to annotations.xlsx plus manifest_changes.csv (every row touched and why).
"""
import re, sys
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/Week9/capstone_folders/capstone")
xlsx = root / "annotations.xlsx"
DROP_SAM_FROM_TEST_CAGED = False   # SAM kept as not_tank; experiment reports with/without SAM


def norm_url(u: str) -> str:
    u = str(u).strip()
    p = urlparse(u)
    host = p.netloc.lower().removeprefix("www.").removeprefix("m.")
    if "youtube.com" in host or "youtu.be" in host:
        vid = parse_qs(p.query).get("v", [None])[0] or p.path.rstrip("/").split("/")[-1]
        return f"youtube:{vid}"
    if "tiktok.com" in host:
        return "tiktok:" + p.path.rstrip("/").split("/")[-1]
    return f"{host}{p.path.rstrip('/')}".lower()


def read_tab(name):
    raw = pd.read_excel(xlsx, sheet_name=name, header=None, dtype=str)
    hdr = next(i for i in range(min(10, len(raw))) if str(raw.iat[i, 0]).strip().lower() in {"file", "video_id"})
    df = raw.iloc[hdr + 1:].copy(); df.columns = [str(c).strip().lower() for c in raw.iloc[hdr]]
    return df[df.iloc[:, 0].notna() & (df.iloc[:, 0].astype(str).str.strip() != "")]


ann, vid = read_tab("annotations"), read_tab("videos")
vid = vid.rename(columns={"platform / source": "platform_source"})
vid["video_id"] = vid["video_id"].str.strip()
# split comes from the videos tab (raw value); the annotations 'split' column is a formula whose cached value
# is lost whenever the file is saved by a script.
ann = ann.drop(columns=[c for c in ["split", "check", "fill_status", "origin (auto)", "label (auto)"] if c in ann.columns])
ann["source_video"] = ann["source_video"].str.strip()
if "group" not in vid.columns:
    vid["group"] = ""
vid["group"] = vid["group"].fillna("").astype(str).str.strip()
df = ann.merge(vid[["video_id", "url", "platform_source", "group", "split"]], left_on="source_video", right_on="video_id", how="left")
df = df[df["video_id"].notna() | df["source_video"].isna()]
assert df["url"].notna().all(), f"videos tab missing ids: {df.loc[df.url.isna(), 'source_video'].tolist()}"

# Source = independence unit. Default: URL. Override per row with the optional 'group' column on the videos tab
# (e.g. give each still in a multi-vehicle gallery its own group). Same group string = same source.
df["source"] = [g if g else norm_url(u) for g, u in zip(df["group"], df["url"])]
df["origin"] = df["platform_source"].str.lower().str.contains("wikimedia").map({True: "archive", False: "combat"})
df["platform"] = df["platform_source"].str.split("/").str[-1].str.strip().str.lower()
df["caged"] = df["caged"].str.strip().str.lower()
df["class"] = df["class"].str.strip().str.lower()
df["view"] = df.get("view", pd.Series(index=df.index, dtype=str)).fillna("").str.strip().str.lower().replace("", "unknown")
df["split"] = df["split"].str.strip()
df["orig_split"] = df["split"]
log = []
def note(i, msg): log.append({"file": df.at[i, "file"], "orig_split": df.at[i, "orig_split"], "change": msg})

# --- 2/3. locate files
files = {}
dups = Counter()
for sub in ["frames", "frames/frames"]:
    for p in (root / sub).glob("*.jpg"):
        dups[p.name] += 1
        files.setdefault(p.name, p.relative_to(root).as_posix())
keep = []
for i, r in df.iterrows():
    name = str(r.file).strip()
    if name not in files:
        pre = re.match(r"(v\d+)_", name).group(1) + "_"
        cands = [n for n in files if n.startswith(pre)]
        if len(cands) == 1:
            note(i, f"filename {name} not found; using {cands[0]}"); name = cands[0]
        else:
            note(i, f"DROPPED: image {name} not found in frames/ or frames/frames/"); continue
    if dups[name] > 1:
        note(i, f"WARNING: {name} exists {dups[name]}x in Drive — delete the extra copy (kept row)")
    df.at[i, "file"] = files[name]; keep.append(i)
df = df.loc[keep]

# --- 4. SAM out of caged test
if DROP_SAM_FROM_TEST_CAGED:
    m = (df.split == "test_caged") & (df["class"] == "sam")
    for i in df[m].index: note(i, "DROPPED: SAM in test_caged but no SAM anywhere in training")
    df = df[~m]

# --- 5. leakage repair
tc_sources = set(df[df.split == "test_caged"].source)
for i, r in df.iterrows():
    if r.source in tc_sources and r.split in ("train", "val") and r.caged == "n":
        df.at[i, "split"] = "test_clean"; note(i, f"MOVED {r.split}->test_clean: shares source {r.source} with test_caged")
    elif r.source in tc_sources and r.split == "sd_ref":
        df.at[i, "split"] = "test_caged"; note(i, f"MOVED sd_ref->test_caged: shares source {r.source} with test_caged")
tc_sources = set(df[df.split == "test_caged"].source)
train_side = set(df[df.split.isin(["train", "val", "sd_ref"])].source)
assert not (tc_sources & train_side), "leak remains"
clean_leak = set(df[df.split == "test_clean"].source) & set(df[df.split.isin(["train", "val"])].source)
assert not clean_leak, f"test_clean leaks: {clean_leak}"

out = pd.DataFrame({
    "file": df.file, "source": df.source, "vehicle": df["class"], "caged": df.caged.map({"y": "yes", "n": "no"}),
    "platform": df.platform, "angle": df.view, "split": df.split.replace({"sd_ref": "caged_ref"}),
    "screen_type": "", "origin": df.origin, "sd_tier": df.get("sd_tier", ""), "video_id": df.source_video, "orig_split": df.orig_split})
out.to_csv(root / "manifest.csv", index=False)
pd.DataFrame(log).to_csv(root / "manifest_changes.csv", index=False)

print(f"manifest.csv: {len(out)} rows -> {root/'manifest.csv'}\n")
out["label"] = out.vehicle.map(lambda v: "tank" if v == "tank" else "not_tank")
print(pd.crosstab(out.split, out.label, margins=True), "\n")
print("distinct sources per split:\n", out.groupby("split").source.nunique(), "\n")
print("origin by split x label:\n", pd.crosstab([out.split, out.label], out.origin), "\n")
print("drone share per split:\n", out.assign(d=out.platform.eq("drone")).groupby("split").d.mean().round(2), "\n")
print(f"{len(log)} changes (see manifest_changes.csv):")
for e in log: print(f"  {e['file']:<16} {e['change']}")

"""One-shot Drive clean-up for the capstone data folder. Run in Colab with Drive mounted:

    !python /content/cageshift/scripts/prepare_drive.py "/content/drive/MyDrive/Week9/capstone_folders/capstone"

  A. Frames: moves frames/frames/*.jpg into frames/ (one folder). Identical duplicates are dropped,
     non-identical name clashes are kept with a suffix and reported. Removes .DS_Store and the empty subfolder.
  B. annotations.xlsx (backup written first; formulas, dropdowns and colours kept):
     - fixes file names that drifted from the image on disk (v24, v77); missing images -> 'excluded' tab (v92)
     - SAM frames are KEPT (not_tank). --drop-sam moves test_caged SAM rows to 'excluded' instead
     - leakage: any video sharing a URL with a test_caged video is moved on the 'videos' tab
       (clean train/val -> test_clean, sd_ref -> test_caged) and noted in its 'notes' cell
     - adds auto columns: videos!J origin (archive|combat), annotations!M origin, annotations!N label
     - extends the videos-tab formulas and dropdowns to row 400 so new rows just work
     - new 'collection_plan' tab: label x origin x split targets, what you have, what is still needed
     - split_plan targets updated to the binary design (SAM rows zeroed)
Use --dry-run to see changes without writing.
"""
import hashlib, re, shutil, sys, datetime as dt
from copy import copy
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import openpyxl
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

args = [a for a in sys.argv[1:] if not a.startswith("--")]
DRY = "--dry-run" in sys.argv
root = Path(args[0] if args else "/content/drive/MyDrive/Week9/capstone_folders/capstone")
FR, SUB = root / "frames", root / "frames" / "frames"
log = []
say = lambda m: (log.append(m), print(m))


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------ A. frames -> one folder
if SUB.exists():
    for p in sorted(SUB.iterdir()):
        if p.name == ".DS_Store":
            if not DRY: p.unlink()
            continue
        if not p.is_file():
            continue
        dest = FR / p.name
        if dest.exists():
            if md5(dest) == md5(p):
                say(f"frames: {p.name} already in frames/ (identical) -> removed duplicate")
                if not DRY: p.unlink()
                continue
            n = 2
            while (FR / f"{p.stem}__dup{n}{p.suffix}").exists(): n += 1
            dest = FR / f"{p.stem}__dup{n}{p.suffix}"
            say(f"frames: NAME CLASH {p.name} differs from frames/{p.name} -> kept as {dest.name}; check by eye")
        if not DRY: shutil.move(str(p), str(dest))
    if not DRY:
        try: SUB.rmdir(); say("frames: removed empty frames/frames/")
        except OSError: say(f"frames: frames/frames/ not empty: {[x.name for x in SUB.iterdir()]}")
for ds in FR.glob(".DS_Store"):
    if not DRY: ds.unlink()
on_disk = {p.name for p in FR.glob("*.jpg")} | ({p.name for p in SUB.glob("*.jpg")} if SUB.exists() else set())
say(f"frames: {len(on_disk)} jpg files available")

# ------------------------------------------------------------------ B. workbook
xlsx = root / "annotations.xlsx"
wb = openpyxl.load_workbook(xlsx)
A, V, SP, EX = wb["annotations"], wb["videos"], wb["split_plan"], wb["excluded"]


def norm_url(u):
    u = str(u or "").strip(); p = urlparse(u)
    host = p.netloc.lower().removeprefix("www.").removeprefix("m.")
    if "youtube.com" in host or "youtu.be" in host:
        return "youtube:" + (parse_qs(p.query).get("v", [None])[0] or p.path.rstrip("/").split("/")[-1])
    if "tiktok.com" in host:
        return "tiktok:" + p.path.rstrip("/").split("/")[-1]
    return (host + p.path.rstrip("/")).lower()


vrow = {}          # video_id -> row
for r in range(2, V.max_row + 1 if V.max_row < 5000 else 3000):
    vid = V.cell(r, 1).value
    if vid: vrow[str(vid).strip()] = r
vsplit = lambda vid: str(V.cell(vrow[vid], 6).value or "").strip() if vid in vrow else ""

arows = [r for r in range(2, 402) if A.cell(r, 1).value or A.cell(r, 2).value]


def exclude(r, reason):
    vid = str(A.cell(r, 2).value or "").strip(); vr = vrow.get(vid)
    EX.append([A.cell(r, 1).value, vid, A.cell(r, 3).value, A.cell(r, 4).value, A.cell(r, 5).value, A.cell(r, 6).value,
               V.cell(vr, 2).value if vr else None, V.cell(vr, 3).value if vr else None, vsplit(vid), reason])
    for c in [1, 2, 3, 4, 5, 6, 7, 8, 10]:
        A.cell(r, c).value = None          # formulas in I, K, L stay; a blank row evaluates to ""
    if vr:
        V.cell(vr, 8).value = ((str(V.cell(vr, 8).value) + " | ") if V.cell(vr, 8).value else "") + f"frame excluded: {reason}"
    say(f"annotations: {vid} -> excluded ({reason})")


# file names vs disk
for r in arows:
    f = str(A.cell(r, 1).value or "").strip()
    if not f or f in on_disk: continue
    m = re.match(r"(v\d+)_", f)
    cands = [n for n in on_disk if m and n.startswith(m.group(1) + "_")]
    if len(cands) == 1:
        A.cell(r, 1).value = cands[0]; say(f"annotations: file {f} -> {cands[0]} (matches image on disk)")
    else:
        exclude(r, "image file missing in frames/")

# SAM out of caged test (opt-in: --drop-sam)
for r in (arows if "--drop-sam" in sys.argv else []):
    if str(A.cell(r, 4).value or "").strip() == "sam" and vsplit(str(A.cell(r, 2).value or "").strip()) == "test_caged":
        exclude(r, "SAM in test_caged; no SAM in train/val/test_clean (binary task)")

# leakage by URL
tc_urls = {norm_url(V.cell(r, 2).value) for v, r in vrow.items() if vsplit(v) == "test_caged"}
for v, r in vrow.items():
    s, u = vsplit(v), norm_url(V.cell(r, 2).value)
    if u not in tc_urls or s in ("test_caged", "test_clean", ""):
        continue
    caged = str(V.cell(r, 5).value or "").strip().lower()
    new = "test_caged" if s == "sd_ref" else ("test_clean" if caged == "n" else None)
    if not new:
        say(f"videos: {v} shares URL with test_caged but is caged in {s} — left for you to decide"); continue
    V.cell(r, 6).value = new
    V.cell(r, 8).value = ((str(V.cell(r, 8).value) + " | ") if V.cell(r, 8).value else "") + f"auto-moved {s}->{new}: same URL as a test_caged video"
    say(f"videos: {v} {s} -> {new} (same URL as a test_caged video)")
    if s == "sd_ref":
        for ar in arows:
            if str(A.cell(ar, 2).value or "").strip() == v and A.cell(ar, 10).value is not None:
                A.cell(ar, 10).value = None     # sd_tier only valid on sd_ref

# ------------------------------------------------------------------ auto columns
hdr_font = copy(V.cell(1, 9).font); hdr_fill = copy(V.cell(1, 9).fill)
grey = copy(V.cell(2, 9).fill)
V.cell(1, 10).value = "origin (auto)"; V.cell(1, 10).font = hdr_font; V.cell(1, 10).fill = hdr_fill
V.column_dimensions["J"].width = 14
g_src, i_src = V.cell(2, 7).value, V.cell(2, 9).value
for r in range(2, 401):
    V.cell(r, 10).value = f'=IF(A{r}="","",IF(ISNUMBER(SEARCH("wikimedia",B{r}&C{r})),"archive","combat"))'
    V.cell(r, 10).fill = copy(grey)
    if V.cell(r, 7).value is None:   # extend formulas for new rows
        V.cell(r, 7).value = g_src.replace("A2", f"A{r}"); V.cell(r, 7).fill = copy(grey)
    if V.cell(r, 9).value is None:
        V.cell(r, 9).value = re.sub(r"(?<![$A-Z])([ADF])2(?!\d)", lambda m: f"{m.group(1)}{r}", i_src); V.cell(r, 9).fill = copy(grey)
V.conditional_formatting = type(V.conditional_formatting)()
V.conditional_formatting.add("I2:I400", FormulaRule(formula=['ISNUMBER(SEARCH("OVER",I2))'], fill=PatternFill("solid", fgColor="FFF4CCCC")))
V.conditional_formatting.add("I2:I400", FormulaRule(formula=['ISNUMBER(SEARCH("FULL",I2))'], fill=PatternFill("solid", fgColor="FFD9EAD3")))
V.data_validations.dataValidation = []
for rng, f in [("D2:D400", '"tank,apc,sam"'), ("E2:E400", '"y,n"'), ("F2:F400", '"train,val,test_clean,test_caged,sd_ref"')]:
    dv = DataValidation(type="list", formula1=f, allow_blank=True); dv.add(rng); V.add_data_validation(dv)
dv = DataValidation(type="custom", formula1="COUNTIF($A$2:$A$400,A2)=1", allow_blank=True,
                    showErrorMessage=True, error="video_id already used"); dv.add("A2:A400"); V.add_data_validation(dv)

for c, h in [(13, "origin (auto)"), (14, "label (auto)")]:
    A.cell(1, c).value = h; A.cell(1, c).font = copy(A.cell(1, 11).font); A.cell(1, c).fill = copy(A.cell(1, 11).fill)
    A.column_dimensions[openpyxl.utils.get_column_letter(c)].width = 13
agrey = copy(A.cell(2, 11).fill)
for r in range(2, 402):
    A.cell(r, 13).value = f'=IF(B{r}="","",IFERROR(INDEX(videos!$J$2:$J$3000,MATCH(B{r},videos!$A$2:$A$3000,0)),""))'
    A.cell(r, 14).value = f'=IF(D{r}="","",IF(D{r}="tank","tank","not_tank"))'
    A.cell(r, 13).fill = copy(agrey); A.cell(r, 14).fill = copy(agrey)

# ------------------------------------------------------------------ split_plan -> binary design
targets = {"tank": [34, 5, 16, 20, 14], "apc": [27, 5, 16, 20, 15], "sam": [0, 0, 0, 0, 2]}
for i, (cls, vals) in enumerate(targets.items()):
    for j, val in enumerate(vals):
        SP.cell(5 + i, 2 + j).value = val
SP.cell(2, 1).value = ("Binary design (tank vs not_tank). Use the 'collection_plan' tab to decide what to collect; "
                       "these per-class targets just mirror it. SAM only kept as 2 caged references.")

# ------------------------------------------------------------------ collection_plan tab
if "collection_plan" in wb.sheetnames: del wb["collection_plan"]
CP = wb.create_sheet("collection_plan", index=wb.sheetnames.index("split_plan") + 1)
bold, white = Font(bold=True), Font(bold=True, color="FFFFFFFF")
dark = PatternFill("solid", fgColor="FF434343"); yellow = PatternFill("solid", fgColor="FFFFF2CC")
CP["A1"] = "Collection plan — tank vs not_tank, by origin (archive = Wikimedia, combat = video / news footage)"; CP["A1"].font = Font(bold=True, size=13)
CP["A2"] = ("Why: every class must appear in both origins in train and in test_clean. Otherwise the model can learn "
            "'archive photo = not_tank', and a clean-vs-caged drop would really be an archive-vs-combat drop.")
CP["A3"] = "Rule for NEW clean test videos: a URL used nowhere else in the sheet. Spread over at least 5 different videos per class."
hdr = ["priority", "split", "label", "origin", "target", "have", "need", "status", "what to collect"]
for j, h in enumerate(hdr, 1):
    c = CP.cell(5, j, h); c.font = white; c.fill = dark
plan = [
    ("P1", "test_clean", "tank", "combat", 10, "clean (no screen) tank frames from NEW combat videos"),
    ("P1", "test_clean", "not_tank", "combat", 10, "clean APC/IFV frames from NEW combat videos"),
    ("P2", "train", "tank", "archive", 13, "Wikimedia tanks (gapfill_v3 can fetch these)"),
    ("P2", "train", "not_tank", "combat", 12, "clean APC/IFV frames from combat videos (not test videos)"),
    ("—", "train", "tank", "combat", 22, "have enough"),
    ("—", "train", "not_tank", "archive", 15, "have enough"),
    ("—", "val", "tank", "archive", 5, "have enough"),
    ("—", "val", "not_tank", "archive", 5, "have enough"),
    ("opt", "val", "tank", "combat", 3, "optional: makes C-tuning see both origins"),
    ("opt", "val", "not_tank", "combat", 3, "optional"),
    ("—", "test_clean", "tank", "archive", 6, "have enough"),
    ("—", "test_clean", "not_tank", "archive", 6, "have enough"),
    ("—", "test_caged", "tank", "combat", 20, "have enough"),
    ("—", "test_caged", "not_tank", "combat", 20, "have enough"),
    ("—", "sd_ref", "tank", "combat", 10, "have enough (k=20 draws across both classes)"),
    ("—", "sd_ref", "not_tank", "combat", 10, "have enough"),
]
for i, (pr, sp, lab, org, tgt, what) in enumerate(plan):
    r = 6 + i
    CP.cell(r, 1, pr); CP.cell(r, 2, sp); CP.cell(r, 3, lab); CP.cell(r, 4, org)
    CP.cell(r, 5, tgt).fill = yellow
    CP.cell(r, 6, f'=COUNTIFS(annotations!$I$2:$I$3000,B{r},annotations!$N$2:$N$3000,C{r},annotations!$M$2:$M$3000,D{r})')
    CP.cell(r, 7, f"=MAX(0,E{r}-F{r})")
    CP.cell(r, 8, f'=IF(F{r}>=E{r},"OK","need "&G{r})')
    CP.cell(r, 9, what)
end = 6 + len(plan) - 1
CP.cell(end + 2, 1, "TOTAL STILL NEEDED (P1+P2)").font = bold
CP.cell(end + 2, 7, f'=SUMIFS(G6:G{end},A6:A{end},"P1")+SUMIFS(G6:G{end},A6:A{end},"P2")').font = bold
CP.cell(end + 4, 1, "Origin balance check (archive share per class)").font = bold
for k, sp in enumerate(["train", "test_clean"]):
    r = end + 5 + k
    CP.cell(r, 1, sp)
    for j, lab in enumerate(["tank", "not_tank"]):
        col = 2 + 2 * j
        CP.cell(r, col, lab)
        CP.cell(r, col + 1, f'=IFERROR(COUNTIFS(annotations!$I$2:$I$3000,"{sp}",annotations!$N$2:$N$3000,"{lab}",annotations!$M$2:$M$3000,"archive")'
                             f'/COUNTIFS(annotations!$I$2:$I$3000,"{sp}",annotations!$N$2:$N$3000,"{lab}"),0)').number_format = "0%"
    CP.cell(r, 6, f'=IF(ABS(C{r}-E{r})<=0.2,"OK","UNBALANCED (gap "&TEXT(ABS(C{r}-E{r}),"0%")&")")')
CP.cell(end + 9, 1, "Optional: 4-6 clean SAM frames in train (Buk/Tor/Pantsir). Without them, caged-SAM errors mix 'never seen a SAM' with the cage effect; the experiment reports results with and without SAM.")
CP.cell(end + 8, 1, "SD reference tiers are no longer needed: the experiment draws k references at random, 10 times per k.")
for col, w in zip("ABCDEFGHI", [10, 12, 10, 9, 8, 7, 7, 11, 62]):
    CP.column_dimensions[col].width = w
red, green = PatternFill("solid", fgColor="FFF4CCCC"), PatternFill("solid", fgColor="FFD9EAD3")
CP.conditional_formatting.add(f"H6:H{end}", FormulaRule(formula=['H6="OK"'], fill=green))
CP.conditional_formatting.add(f"H6:H{end}", FormulaRule(formula=['LEFT(H6,4)="need"'], fill=red))
CP.conditional_formatting.add(f"F{end+5}:F{end+6}", FormulaRule(formula=[f'F{end+5}="OK"'], fill=green))
CP.conditional_formatting.add(f"F{end+5}:F{end+6}", FormulaRule(formula=[f'LEFT(F{end+5},4)="UNBA"'], fill=red))
CP.freeze_panes = "A6"

# README note
R = wb["README"]
R.append([]); R.append([f"{dt.date.today()} changes (prepare_drive.py)"])
for m in log: R.append(["", m])

if DRY:
    print("\n--dry-run: nothing written"); sys.exit()
bak = root / f"annotations_backup_{dt.datetime.now():%Y%m%d_%H%M%S}.xlsx"
shutil.copy(xlsx, bak)
wb.save(xlsx)
print(f"\nSaved {xlsx}  (backup: {bak.name}). Open it in Google Sheets/Excel once so formulas recalculate.")

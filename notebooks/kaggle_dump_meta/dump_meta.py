"""Dump exact Excel/CSV ground-truth rows for ISLVT and ISL-CSLTR plus biswajit002 session-by-class counts."""
import collections, json, re, zipfile, xml.etree.ElementTree as ET
from pathlib import Path

inp = Path("/kaggle/input")
out = {}

def _col_idx(cell_ref: str) -> int:
    m = re.match(r"([A-Za-z]+)", cell_ref or "")
    if not m:
        return -1
    idx = 0
    for ch in m.group(1).upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1

def read_xlsx_sheets(xlsx_path: Path, max_rows: int = 250):
    with zipfile.ZipFile(xlsx_path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            r_xml = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in r_xml.findall("s:si", ns):
                shared.append("".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
        sheets = sorted([n for n in z.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")])
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        all_sheets = {}
        for sh in sheets:
            sroot = ET.fromstring(z.read(sh))
            rows = []
            for row in sroot.findall(".//s:row", ns)[:max_rows]:
                row_map = {}
                max_c = -1
                seq_c = 0
                for c in row.findall("s:c", ns):
                    ci = _col_idx(c.attrib.get("r", ""))
                    if ci < 0:
                        ci = seq_c
                    seq_c = ci + 1
                    t = c.attrib.get("t")
                    v = c.find("s:v", ns)
                    if v is None:
                        isel = c.find("s:is", ns)
                        val = "".join(x.text or "" for x in isel.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")) if isel is not None else ""
                    elif t == "s":
                        val = shared[int(v.text)]
                    else:
                        val = v.text or ""
                    row_map[ci] = val
                    if ci > max_c:
                        max_c = ci
                rows.append([row_map.get(i, "") for i in range(max_c + 1)])
            all_sheets[sh] = rows
        return all_sheets

# 1. ISLVT Excel + ALL filenames (plus relative path from ISLVT root)
xh = list(inp.rglob("marathi-English_ISLgloss1.xlsx"))
if xh:
    out["islvt_excel_sheets"] = read_xlsx_sheets(xh[0], 300)
    out["islvt_root"] = str(xh[0].parent)
    out["islvt_mp4s"] = sorted([str(p.relative_to(xh[0].parent)) for p in xh[0].parent.rglob("*.mp4")])
else:
    out["islvt_xlsx_candidates"] = [str(p) for p in inp.rglob("*.xlsx")]

# 2. ISL-CSLTR glosses + details xlsx + txt
gh = list(inp.rglob("ISL Corpus sign glosses.csv"))
if gh:
    out["csltr_gloss_csv"] = gh[0].read_text(encoding="utf-8", errors="ignore").splitlines()
dh = list(inp.rglob("ISL_CSLRT_Corpus details.xlsx"))
if dh:
    out["csltr_details_sheets"] = read_xlsx_sheets(dh[0], 250)
th = list(inp.rglob("ISL_CSLRT.txt"))
if th:
    out["csltr_txt"] = th[0].read_text(encoding="utf-8", errors="ignore")[:5000]

# Also list folder names in Videos_Sentence_Level & sample filenames
vs = list(inp.rglob("Videos_Sentence_Level"))
if vs:
    csltr_folders = {}
    for d in sorted(vs[0].iterdir()):
        if d.is_dir():
            csltr_folders[d.name] = sorted([p.name for p in d.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".avi")])
    out["csltr_video_folders"] = csltr_folders

# 3. biswajit002 session x class table
bh = list(inp.rglob("ISL DATA COMPILED AND CROPPED"))
if bh:
    tbl = {}
    for d in sorted(bh[0].iterdir()):
        if not d.is_dir(): continue
        cnt = collections.Counter()
        for p in d.iterdir():
            if p.suffix.lower() in (".mp4", ".mov", ".avi"):
                if p.stem.startswith("20241003"): cnt["sess_20241003"] += 1
                elif p.stem.startswith("20241004"): cnt["sess_20241004"] += 1
                elif p.stem.startswith("VID_202410"): cnt["sess_VID202410"] += 1
                else: cnt["other_" + p.stem[:8]] += 1
        tbl[d.name] = dict(cnt)
    out["biswajit_sessions"] = tbl

Path("/kaggle/working/exact_meta_dump.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("SAVED exact_meta_dump.json | islvt_mp4s=", len(out.get("islvt_mp4s", [])), "csltr_gloss=", len(out.get("csltr_gloss_csv", [])), "csltr_folders=", len(out.get("csltr_video_folders", {})))

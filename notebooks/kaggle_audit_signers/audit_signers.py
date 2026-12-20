"""Fast CPU audit of signer structure, resolutions, durations, and filenames across all 3 Pure-ISL HD datasets."""
import collections, json, re, cv2
from pathlib import Path

inp = Path("/kaggle/input")
out = {}

# 1. ISL-CSLTR Videos_Sentence_Level
c_hits = list(inp.rglob("Videos_Sentence_Level"))
if c_hits:
    c_root = c_hits[0]
    res_cnt = collections.Counter()
    cnt_per_sent = collections.Counter()
    samples = []
    name_patterns = collections.Counter()
    for d in sorted(c_root.iterdir()):
        if not d.is_dir(): continue
        vids = sorted([p for p in d.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".avi")])
        cnt_per_sent[len(vids)] += 1
        for p in vids:
            cap = cv2.VideoCapture(str(p))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
            cap.release()
            res_cnt[f"{w}x{h}"] += 1
            # Extract trailing token / signer hint pattern
            stem = p.stem
            if re.search(r"\(\d+\)$", stem):
                name_patterns["paren_" + re.search(r"\((\d+)\)$", stem).group(1)] += 1
            elif re.search(r"_\d+$", stem):
                name_patterns["under_" + re.search(r"_(\d+)$", stem).group(1)] += 1
            else:
                name_patterns["other"] += 1
            if len(samples) < 35:
                samples.append({"sent": d.name, "file": p.name, "res": f"{w}x{h}", "dur": round(nf/max(fps,1),2)})
    out["csltr_vids"] = {
        "folders": sum(cnt_per_sent.values()),
        "resolutions": dict(res_cnt.most_common(15)),
        "vids_per_sent_dist": dict(sorted(cnt_per_sent.items())),
        "filename_patterns": dict(name_patterns.most_common(20)),
        "samples": samples,
    }

# Also inspect any metadata CSV/XLSX in drblack00
c_meta = [str(p) for p in inp.rglob("*.csv")] + [str(p) for p in inp.rglob("*.xlsx")] + [str(p) for p in inp.rglob("*.txt")]
out["meta_files"] = c_meta[:50]

# Read first 20 lines of any CSV under drblack
for mp in c_meta:
    if "csltr" in mp.lower() and mp.lower().endswith(".csv"):
        try:
            out["csltr_csv_head_" + Path(mp).name] = Path(mp).read_text(encoding="utf-8", errors="ignore").splitlines()[:15]
        except Exception:
            pass

# 2. biswajit002
b_hits = list(inp.rglob("ISL DATA COMPILED AND CROPPED"))
if b_hits:
    b_root = b_hits[0]
    b_samples = []
    b_prefixes = collections.Counter()
    b_res = collections.Counter()
    for d in sorted(b_root.iterdir()):
        if not d.is_dir(): continue
        vids = sorted([p for p in d.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".avi")])
        for i, p in enumerate(vids):
            b_prefixes[p.stem[:10]] += 1
            if i < 2 and len(b_samples) < 20:
                b_samples.append({"cls": d.name, "file": p.name})
            if i == 0:
                cap = cv2.VideoCapture(str(p))
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                b_res[f"{w}x{h}"] += 1
    out["biswajit"] = {"prefixes_top": dict(b_prefixes.most_common(20)), "sample_res": dict(b_res), "samples": b_samples}

# 3. ISLVT
i_hits = list(inp.rglob("marathi-English_ISLgloss1.xlsx"))
if i_hits:
    i_dir = i_hits[0].parent
    vids = sorted(i_dir.glob("*.mp4"))
    out["islvt"] = {"count": len(vids), "samples": [p.name for p in vids[:25]]}

# 4. Also inspect Frames_Sentence_Level signer folder structure to cross-check Videos_Sentence_Level
f_hits = list(inp.rglob("Frames_Sentence_Level"))
if f_hits:
    f_root = f_hits[0]
    sub_names = collections.Counter()
    for d in sorted(f_root.iterdir()):
        if not d.is_dir(): continue
        for sd in d.iterdir():
            if sd.is_dir(): sub_names[sd.name] += 1
    out["csltr_frames_subfolders"] = dict(sub_names.most_common(20))

Path("/kaggle/working/signer_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2)[:4000])

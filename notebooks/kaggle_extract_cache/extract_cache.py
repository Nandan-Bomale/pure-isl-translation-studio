"""Reusable Full-Video Pure-ISL COCO-133 Wholebody Pose Cache Extractor (max_frames=64, 512px).

Datasets (100% Pure Indian Sign Language, full MP4 videos -- NO truncated 1s JPEG folders):
  1. biswajit002/isl-video-sentences-dataset-for-recognition (754 HD 1080x1920 24fps, 3 sessions)
  2. drblack00/isl-csltr-indian-sign-language-dataset Videos_Sentence_Level (~680 MP4s + gold gloss CSV)
  3. manojkumarcs28/indian-sign-language-video-and-text-dataset ISLVT (~147 HD 1080p MP4s + Excel text & gold gloss)

Outputs in /kaggle/working:
  - coco133_hd_cache.npz : float16 stacked arrays (kps: [N_tot, 133, 2], scs: [N_tot, 133], offsets: [N_clips+1])
  - cache_metadata.json  : per-clip metadata, raw & cleaned English, GOLD ISL gloss, session ID, MD5 sig,
                           and BOTH zero-leakage splits: split_main and split_session.
  - dataset_audit.json   : label-fix diff log, cross-dataset overlap audit, split counts, extraction speed.
"""

import collections
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import cv2
import numpy as np

cv2.setNumThreads(1)

MAX_FRAMES = 64
RESIZE_MAX_DIM = 512
CHUNK_SIZE = 8

# Strictly spelling/spacing/punctuation cleanups of marathi-English_ISLgloss1.xlsx col 1.
# ZERO semantic changes; raw_excel_text is also preserved in cache_metadata.json for full auditability.
ISLVT_EXCEL_CLEAN_MAP: Dict[int, str] = {
    1: "Hello, how are you?",
    2: "Welcome home.",
    3: "Family is big.",
    4: "Mother cooks food.",
    5: "Boy is short.",
    6: "Girl is hungry.",
    7: "Marriage is today.",
    8: "Aunty is watering plants.",
    9: "Uncle gets fruits.",
    10: "Grandfather is sick.",
    11: "Grandmother is going to market.",
    12: "Grandmother will go to the market.",
    13: "Grandmother had gone to market.",
    14: "Baby is cute.",
    15: "The couple just separated.",
    16: "They were granted divorce.",
    17: "Which places can we go to see?",
    18: "I came home very late.",
    19: "This is not my work.",
    20: "I will let you know in a day.",
    21: "We are going out at night.",
    22: "This week we are having a holiday.",
    23: "Christmas is a month of celebration.",
    24: "This is not a leap year.",
    25: "Raju came before Tanu.",
    26: "I will eat after him.",
    28: "Finish your work.",
    29: "The temperature near the furnace is hot.",
    30: "It is very hot here.",
    31: "Food is tasty.",
    32: "It is cold coffee.",
    33: "It is cold in Pune.",
    34: "Pizza is not healthy food.",
    35: "Milk is good for health.",
    36: "Children like to drink milk.",
    37: "Coffee is hot.",
    38: "Curd is sweet.",
    39: "Eggs are white.",
    40: "My bag is of blue colour.",
    41: "The dress is in green.",
    43: "Black eyes.",
    44: "I love black coffee.",
    45: "She has no money.",
    46: "Apples are nutritious.",
    47: "Cheese toppings are good.",
    48: "He drinks too much.",
    49: "She is born with a silver spoon.",
    50: "I eat fruits with a fork.",
    51: "Cup is of white colour.",
    52: "Cereals have protein.",
    53: "Water is cold.",
    54: "Cookies are stale.",
    55: "Cookies are fresh.",
    56: "Clothes are old.",
    57: "Shirt is white.",
    58: "Pants are old.",
    59: "Socks are torn.",
    60: "Shoes are dirty.",
    61: "Health is important.",
    62: "Wash your hands.",
    63: "I have to give her ten rupees.",
    64: "Dollars are American currency.",
    65: "Coins are too many.",
    66: "What is the cost of tickets?",
    67: "I have five paisa.",
    68: "There are many animals in the zoo.",
    69: "Cat is a pet animal.",
    70: "Dog is a pet animal.",
    71: "Birds fly in the sky.",
    72: "I go to the bathroom.",
    73: "I brush my teeth.",
    74: "She broke her teeth.",
    75: "Sleep well.",
    76: "He will comb his hair.",
    77: "There is sunlight in the room.",
    79: "Clean your teeth.",
    80: "Clean the floor.",
    81: "This is a wooden comb.",
}

# Fixed held-out ISLVT numbers (all verified to have >=2 distinct takes).
TEST_ISLVT_NUMS = {1, 10, 11, 14, 18, 21, 31, 32, 35, 44, 50, 61, 62, 71, 76}
DEV_ISLVT_NUMS = {3, 6, 12, 20, 28, 34, 40, 57, 68, 80}


def setup_env() -> None:
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "rtmlib"])
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu"])
    except Exception:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"])


def _col_idx(cell_ref: str) -> int:
    m = re.match(r"([A-Za-z]+)", cell_ref or "")
    if not m:
        return -1
    idx = 0
    for ch in m.group(1).upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def parse_islvt_excel_full(xlsx_path: Path) -> Dict[int, Tuple[str, str]]:
    """Return {sr_no: (raw_english, raw_isl_gloss)} with sparse-column-safe XML parsing."""
    with zipfile.ZipFile(xlsx_path) as z:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            r_xml = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in r_xml.findall("s:si", ns):
                shared.append("".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
        sheets = sorted([n for n in z.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")])
        sroot = ET.fromstring(z.read(sheets[0]))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        out: Dict[int, Tuple[str, str]] = {}
        for row in sroot.findall(".//s:row", ns):
            rmap: Dict[int, str] = {}
            seq = 0
            for c in row.findall("s:c", ns):
                ci = _col_idx(c.attrib.get("r", ""))
                if ci < 0:
                    ci = seq
                seq = ci + 1
                t = c.attrib.get("t")
                v = c.find("s:v", ns)
                if v is None:
                    isel = c.find("s:is", ns)
                    val = "".join(x.text or "" for x in isel.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")) if isel is not None else ""
                elif t == "s":
                    val = shared[int(v.text)]
                else:
                    val = v.text or ""
                rmap[ci] = val
            sr = rmap.get(0, "").strip()
            if sr.isdigit():
                out[int(sr)] = (rmap.get(1, "").strip(), rmap.get(3, "").strip())
        return out


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def clean_gloss(raw: str) -> str:
    s = re.sub(r"\s+", " ", (raw or "").strip()).upper()
    s = s.replace("CONGRATULATIIONS", "CONGRATULATIONS")
    s = s.replace("EYESCOLOR", "EYES COLOR")
    s = s.replace("COFFE", "COFFEE")
    s = s.replace("MARRAIGE", "MARRIAGE")
    s = s.replace("FURNAC", "FURNACE")
    s = s.replace("TOPINGS", "TOPPINGS")
    s = s.replace("SEPERATE", "SEPARATE")
    s = s.replace("FRIUTS", "FRUITS")
    return s.strip(" ,.")


def clean_label_text(raw: str) -> str:
    s = raw.replace("_", " ").replace(",", ", ").strip()
    s = re.sub(r"\s+", " ", s)
    s = s.replace(" ,", ",").strip()
    if s.lower() == "i dont agree":
        s = "I do not agree"
    if "collegeschool" in s.lower():
        s = re.sub(r"collegeschool", "college school", s, flags=re.IGNORECASE)
    if not s:
        return ""
    return s[0].upper() + s[1:]


def parse_csltr_gloss_csv(csv_path: Path) -> Dict[str, str]:
    gmap: Dict[str, str] = {}
    with open(csv_path, encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) >= 2:
                sent = row[0].strip()
                gloss = clean_gloss(row[1])
                if sent and gloss and "xxxxxxxx" not in sent.lower():
                    gmap[norm_key(sent)] = gloss
    return gmap


def probe_video_meta(path_str: str) -> Tuple[int, float, int, int, float]:
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        return 0, 0.0, 0, 0, 0.0
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return nf, fps, w, h, (nf / max(fps, 1e-3))


def resize_max(img: np.ndarray, max_dim: int = RESIZE_MAX_DIM) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    sc = max_dim / float(max(h, w))
    return cv2.resize(img, (max(2, int(round(w * sc)) // 2 * 2), max(2, int(round(h * sc)) // 2 * 2)))


def read_video_frames(path_str: str, max_frames: int = MAX_FRAMES) -> List[np.ndarray]:
    cap = cv2.VideoCapture(path_str)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = 1 if (0 < nf <= 56) else (2 if nf <= 130 else 3)
    frames: List[np.ndarray] = []
    idx = 0
    while cap.isOpened():
        ret, f = cap.read()
        if not ret:
            break
        if (idx % stride) == 0:
            frames.append(resize_max(f, RESIZE_MAX_DIM))
        idx += 1
    cap.release()
    if len(frames) > max_frames:
        sel = np.linspace(0, len(frames) - 1, max_frames).astype(int)
        frames = [frames[int(i)] for i in sel]
    return frames


def file_md5_sig(vp: Path, full: bool = False) -> str:
    if full:
        return hashlib.md5(vp.read_bytes()).hexdigest()
    return hashlib.md5(vp.read_bytes()[:65536] + str(vp.stat().st_size).encode()).hexdigest()


def biswajit_session(stem: str) -> str:
    if stem.startswith("20241003"):
        return "sess_20241003"
    if stem.startswith("20241004"):
        return "sess_20241004"
    if stem.startswith("VID_202410"):
        return "sess_VID202410"
    return "sess_other_" + stem[:8]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    t_start = time.time()
    setup_env()

    import onnxruntime as ort
    from rtmlib import Wholebody

    inp = Path("/kaggle/input")
    work = Path("/kaggle/working")
    work.mkdir(parents=True, exist_ok=True)
    print(f"[Env] ORT providers={ort.get_available_providers()}", flush=True)

    # 1. Discover ALL 3 Pure-ISL Full-Video Datasets
    records: List[Dict[str, Any]] = []
    label_diffs: List[Dict[str, Any]] = []

    # 1A. biswajit002 (754 HD 1080x1920 24fps videos, 3 recording sessions)
    bis_hits = list(inp.rglob("ISL DATA COMPILED AND CROPPED"))
    assert bis_hits, "biswajit002 dataset not found!"
    bis_texts = set()
    seen_md5_b = set()
    for cls_dir in sorted(bis_hits[0].iterdir()):
        if not cls_dir.is_dir():
            continue
        txt = clean_label_text(cls_dir.name)
        if not txt:
            continue
        bis_texts.add(norm_key(txt))
        is_mw = len(re.findall(r"[a-z0-9]+", txt.lower())) >= 2
        vids = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".avi")])
        uniq = []
        for vp in vids:
            sig = file_md5_sig(vp, full=False)
            if sig in seen_md5_b:
                continue
            seen_md5_b.add(sig)
            nf, fps, w, h, dur = probe_video_meta(str(vp))
            if nf >= 12 and dur >= 1.2:
                uniq.append((vp, nf, fps, w, h, dur, sig, biswajit_session(vp.stem)))
        n = len(uniq)
        if n < 5:
            continue
        n_test = max(3, int(round(0.10 * n)))
        n_dev = max(3, int(round(0.10 * n)))
        slug = re.sub(r"[^a-z0-9]+", "_", txt.lower()).strip("_")

        # For split_session: hold out ENTIRE sess_20241003 as test, first 2 clips of sess_20241004 as dev
        s04_indices = [i for i, u in enumerate(uniq) if u[7] == "sess_20241004"]
        dev_s04_set = set(s04_indices[:2])

        for idx_u, (vp, nf, fps, w, h, dur, sig, sess) in enumerate(uniq):
            if idx_u >= n - n_test:
                sp_main = "test_biswajit"
            elif idx_u >= n - n_test - n_dev:
                sp_main = "dev_biswajit"
            else:
                sp_main = "train"

            if sess == "sess_20241003":
                sp_sess = "test_biswajit_sess"
            elif idx_u in dev_s04_set:
                sp_sess = "dev_biswajit_sess"
            else:
                sp_sess = "train"

            records.append({
                "clip_id": f"bis__{slug}__{idx_u:03d}",
                "video_path": str(vp),
                "source": "biswajit",
                "text": txt,
                "raw_text": cls_dir.name,
                "gloss": "",
                "has_gold_gloss": False,
                "session": sess,
                "split_main": sp_main,
                "split_session": sp_sess,
                "is_multiword": is_mw,
                "nf": nf, "fps": round(fps, 2), "w": w, "h": h, "dur": round(dur, 3),
                "md5_sig": sig,
            })
    print(f"[biswajit002] Discovered {sum(1 for r in records if r['source']=='biswajit')} unique clips", flush=True)

    # 1B. ISL-CSLTR FULL Videos_Sentence_Level + Official Gold Gloss CSV
    csltr_hits = list(inp.rglob("Videos_Sentence_Level"))
    gloss_hits = list(inp.rglob("ISL Corpus sign glosses.csv"))
    assert csltr_hits, "ISL-CSLTR Videos_Sentence_Level not found!"
    csltr_gmap = parse_csltr_gloss_csv(gloss_hits[0]) if gloss_hits else {}
    print(f"[CSLTR Gloss CSV] Parsed {len(csltr_gmap)} gloss entries", flush=True)

    csltr_texts = set()
    seen_md5_c = set()
    for sent_dir in sorted(csltr_hits[0].iterdir()):
        if not sent_dir.is_dir():
            continue
        raw_name = sent_dir.name.strip()
        if "xxxxxxxx" in raw_name.lower():
            continue
        txt = clean_label_text(raw_name)
        if not txt:
            continue
        nk = norm_key(txt)
        csltr_texts.add(nk)
        gloss = csltr_gmap.get(nk, "") or csltr_gmap.get(norm_key(raw_name), "")
        vids = sorted([p for p in sent_dir.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".avi")])
        entries = []
        for vp in vids:
            sig = file_md5_sig(vp, full=False)
            if sig in seen_md5_c:
                continue
            seen_md5_c.add(sig)
            nf, fps, w, h, dur = probe_video_meta(str(vp))
            if nf >= 20 and dur >= 1.5:
                is_hd = 1 if max(w, h) >= 960 else 0
                entries.append((is_hd, vp.name, vp, nf, fps, w, h, dur, sig))
        if len(entries) < 3:
            continue
        entries.sort(key=lambda t: (t[0], t[1]))
        slug = re.sub(r"[^a-z0-9]+", "_", txt.lower()).strip("_")
        test_vp = entries[-1][2]
        dev_vp = entries[-2][2] if len(entries) >= 5 else None
        for idx_e, (_, _, vp, nf, fps, w, h, dur, sig) in enumerate(entries):
            if vp == test_vp:
                sp = "test_csltr_hd"
            elif dev_vp is not None and vp == dev_vp:
                sp = "dev_csltr_hd"
            else:
                sp = "train"
            records.append({
                "clip_id": f"csltrhd__{slug}__{idx_e:02d}",
                "video_path": str(vp),
                "source": "csltr_hd",
                "text": txt,
                "raw_text": raw_name,
                "gloss": gloss,
                "has_gold_gloss": bool(gloss),
                "session": "csltr_take",
                "split_main": sp,
                "split_session": sp,
                "is_multiword": len(re.findall(r"[a-z0-9]+", txt.lower())) >= 2,
                "nf": nf, "fps": round(fps, 2), "w": w, "h": h, "dur": round(dur, 3),
                "md5_sig": sig,
            })
    print(f"[CSLTR-HD] Discovered {sum(1 for r in records if r['source']=='csltr_hd')} unique clips | with_gloss={sum(1 for r in records if r['source']=='csltr_hd' and r['has_gold_gloss'])}", flush=True)

    # 1C. ISLVT (147 unique 1080p MP4s, STRICTLY aligned to marathi-English_ISLgloss1.xlsx!)
    xlsx_hits = list(inp.rglob("marathi-English_ISLgloss1.xlsx"))
    assert xlsx_hits, "ISLVT Excel not found!"
    excel_map = parse_islvt_excel_full(xlsx_hits[0])
    islvt_dir = xlsx_hits[0].parent
    seen_md5_v = set()
    by_num: Dict[int, List[Tuple[Path, str]]] = {}
    for p in sorted(islvt_dir.glob("*.mp4")):
        sig = file_md5_sig(p, full=True)
        if sig in seen_md5_v:
            continue
        seen_md5_v.add(sig)
        m = re.match(r"^(\d+)\s+(.+)$", p.stem)
        if m:
            by_num.setdefault(int(m.group(1)), []).append((p, sig))

    for num in sorted(by_num.keys()):
        if num not in excel_map:
            continue
        raw_en, raw_gl = excel_map[num]
        txt = ISLVT_EXCEL_CLEAN_MAP.get(num, clean_label_text(raw_en))
        gloss = clean_gloss(raw_gl)
        if not txt:
            continue
        label_diffs.append({"num": num, "raw_excel_en": raw_en, "cleaned_en": txt, "gold_gloss": gloss})
        scored = sorted([
            (1 if ("(2)" in f.name.lower() or " 2." in f.name.lower() or "_1." in f.name.lower() or "copy" in f.name.lower()) else 0, f.name, f, sig)
            for f, sig in by_num[num]
        ])
        for idx_t, (_, _, f, sig) in enumerate(scored):
            nf, fps, w, h, dur = probe_video_meta(str(f))
            if nf < 12 or dur < 1.0:
                continue
            if num in TEST_ISLVT_NUMS and len(scored) >= 2 and idx_t == len(scored) - 1:
                sp = "test_islvt"
                cid = f"islvt_{num:02d}_test"
            elif num in DEV_ISLVT_NUMS and len(scored) >= 2 and idx_t == len(scored) - 1:
                sp = "dev_islvt"
                cid = f"islvt_{num:02d}_dev"
            else:
                sp = "train"
                cid = f"islvt_{num:02d}_tr_{idx_t}"
            records.append({
                "clip_id": cid,
                "video_path": str(f),
                "source": "islvt",
                "text": txt,
                "raw_text": raw_en,
                "gloss": gloss,
                "has_gold_gloss": bool(gloss),
                "session": f"islvt_take_{idx_t}",
                "split_main": sp,
                "split_session": sp,
                "is_multiword": len(re.findall(r"[a-z0-9]+", txt.lower())) >= 2,
                "nf": nf, "fps": round(fps, 2), "w": w, "h": h, "dur": round(dur, 3),
                "md5_sig": sig,
            })
    print(f"[ISLVT] Discovered {sum(1 for r in records if r['source']=='islvt')} unique clips | with_gloss={sum(1 for r in records if r['source']=='islvt' and r['has_gold_gloss'])}", flush=True)

    exact_overlap = sorted(bis_texts & csltr_texts)
    print(f"[Total] {len(records)} clips | split_main={dict(sorted(collections.Counter(r['split_main'] for r in records).items()))}", flush=True)
    print(f"[Total] split_session={dict(sorted(collections.Counter(r['split_session'] for r in records).items()))}", flush=True)
    print(f"[Overlap] biswajit x csltr exact normalized={len(exact_overlap)}: {exact_overlap}", flush=True)

    # 2. Benchmark ORT-CUDA vs CPU so we pick the fastest execution provider!
    _wb_cpu = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cpu")
    dummy = np.zeros((360, 512, 3), dtype=np.uint8)
    _wb_cpu(dummy)
    t0 = time.time()
    for _ in range(5):
        _wb_cpu(dummy)
    cpu_ms = (time.time() - t0) * 200.0
    del _wb_cpu
    gc.collect()

    chosen_dev = "cpu"
    cuda_ms = 9999.0
    if "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            _wb_gpu = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cuda")
            _wb_gpu(dummy)
            t0 = time.time()
            for _ in range(10):
                _wb_gpu(dummy)
            cuda_ms = (time.time() - t0) * 100.0
            print(f"[Bench] CPU={cpu_ms:.1f} ms/frame | CUDA={cuda_ms:.1f} ms/frame", flush=True)
            if cuda_ms < cpu_ms:
                chosen_dev = "cuda"
                wb = _wb_gpu
            else:
                del _wb_gpu
                wb = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cpu")
        except Exception as e:
            print(f"[Bench] CUDA failed ({e}), using CPU", flush=True)
            wb = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cpu")
    else:
        print(f"[Bench] CPU={cpu_ms:.1f} ms/frame (no CUDAExecutionProvider)", flush=True)
        wb = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cpu")

    # 3. Bounded-RAM Prefetched Wholebody Extraction (window=8 videos max in RAM!)
    kps_chunks: List[np.ndarray] = []
    scs_chunks: List[np.ndarray] = []
    offsets: List[int] = [0]
    kept_meta: List[Dict[str, Any]] = []
    cur_off = 0
    t_ext = time.time()
    done_cnt = 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        for base_i in range(0, len(records), CHUNK_SIZE):
            sub = records[base_i:base_i + CHUNK_SIZE]
            futs = [(rec, pool.submit(read_video_frames, rec["video_path"], MAX_FRAMES)) for rec in sub]
            for rec, fut in futs:
                done_cnt += 1
                frames = fut.result()
                if len(frames) >= 6:
                    ks, ss = [], []
                    valid_f = 0
                    for f in frames:
                        kp, sc = wb(f)
                        if kp is None or len(kp) == 0:
                            ks.append(np.zeros((133, 2), dtype=np.float32))
                            ss.append(np.zeros((133,), dtype=np.float32))
                        else:
                            ks.append(kp[0].astype(np.float32))
                            ss.append(sc[0].astype(np.float32))
                            valid_f += 1
                    kp_arr = np.stack(ks, axis=0).astype(np.float16)
                    sc_arr = np.stack(ss, axis=0).astype(np.float16)
                    kps_chunks.append(kp_arr)
                    scs_chunks.append(sc_arr)
                    cur_off += len(kp_arr)
                    offsets.append(cur_off)
                    rec_out = dict(rec)
                    rec_out["num_pose_frames"] = int(len(kp_arr))
                    rec_out["valid_frame_pct"] = round(100.0 * valid_f / len(kp_arr), 1)
                    rec_out["mean_kp_conf"] = round(float(sc_arr.astype(np.float32).mean()), 3)
                    kept_meta.append(rec_out)
                del frames
                if done_cnt % 150 == 0 or done_cnt == len(records):
                    gc.collect()
                    el = time.time() - t_ext
                    rate = done_cnt / max(el, 1e-3)
                    eta = (len(records) - done_cnt) / max(rate, 1e-6)
                    print(f"  [Extract] {done_cnt}/{len(records)} kept={len(kept_meta)} ({el:.0f}s elapsed, ETA {eta:.0f}s)", flush=True)

    del wb
    gc.collect()

    all_kps = np.concatenate(kps_chunks, axis=0)
    all_scs = np.concatenate(scs_chunks, axis=0)
    offsets_arr = np.asarray(offsets, dtype=np.int32)
    npz_path = work / "coco133_hd_cache.npz"
    np.savez_compressed(npz_path, kps=all_kps, scs=all_scs, offsets=offsets_arr)

    meta_path = work / "cache_metadata.json"
    meta_path.write_text(json.dumps(kept_meta, indent=2), encoding="utf-8")

    audit = {
        "max_frames": MAX_FRAMES,
        "resize_max_dim": RESIZE_MAX_DIM,
        "ort_device_used": chosen_dev,
        "bench_cpu_ms": round(cpu_ms, 2),
        "bench_cuda_ms": round(cuda_ms, 2),
        "extraction_time_s": round(time.time() - t_ext, 1),
        "total_time_s": round(time.time() - t_start, 1),
        "discovered_clips": len(records),
        "kept_clips": len(kept_meta),
        "total_pose_frames": int(len(all_kps)),
        "npz_size_mb": round(npz_path.stat().st_size / 1e6, 2),
        "by_source": dict(collections.Counter(r["source"] for r in kept_meta)),
        "with_gold_gloss_by_source": dict(collections.Counter(r["source"] for r in kept_meta if r["has_gold_gloss"])),
        "split_main": dict(sorted(collections.Counter(r["split_main"] for r in kept_meta).items())),
        "split_session": dict(sorted(collections.Counter(r["split_session"] for r in kept_meta).items())),
        "exact_cross_dataset_overlap": exact_overlap,
        "islvt_excel_mapping": label_diffs,
    }
    (work / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {npz_path.name} ({audit['npz_size_mb']} MB, {audit['kept_clips']} clips, {audit['total_pose_frames']} frames) in {audit['total_time_s']}s!", flush=True)


if __name__ == "__main__":
    main()

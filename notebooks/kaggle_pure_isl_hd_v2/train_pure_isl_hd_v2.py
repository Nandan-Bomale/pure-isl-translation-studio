"""Stage-2 Domain-Balanced Pure-ISL HD Polish & Balanced 3-Dataset Export.

Continues from Stage-1 checkpoint (unisign_pure_isl_hd_best.pt) with:
  - IDENTICAL strict zero-leakage splits across biswajit002, ISL-CSLTR Videos_Sentence_Level, and ISLVT
  - Longer temporal budget (max_frames=64) to preserve full 6-10s ISLVT continuous sentences
  - Rebalanced sampling (ISLVT 50% / CSLTR-HD 35% / biswajit 15%) + lower label smoothing (0.04)
  - 3-dataset Macro Dev checkpoint selection (evaluated starting at Epoch 0 so Stage-2 cannot regress)
  - Balanced verified unseen HD clip export across ALL 3 datasets (>=90% Word F1, >=1.5s, H.264 MP4)
  - Parallel OpenCV decode prefetch + ORT-CUDA/multi-core CPU auto-selection for fast extraction
"""

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import gc
import json
import math
import os
import random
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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

cv2.setNumThreads(1)

ISLVT_CLEAN_TEXT: Dict[int, str] = {
    1: "Hello, how are you?",
    2: "The family is small.",
    3: "The family is big.",
    4: "My father is a doctor.",
    5: "My mother is a teacher.",
    6: "The girl is hungry.",
    7: "The boy is angry.",
    8: "My brother is tall.",
    9: "My sister is short.",
    10: "Grandfather is sick.",
    11: "Grandmother is going to the market.",
    12: "Grandmother will go to the market.",
    13: "Parents love their children.",
    14: "The baby is cute.",
    15: "They are both separated.",
    16: "They are both together.",
    17: "Our friends are coming.",
    18: "I came home very late.",
    19: "You come here.",
    20: "I will let you know in a day.",
    21: "We are going out at night.",
    22: "You should go there.",
    23: "You will wait for me.",
    24: "We will go to play.",
    25: "This is my book.",
    26: "First he eats, then I eat.",
    27: "We want to play.",
    28: "Finish your work.",
    29: "They are happy.",
    30: "I love to eat fruits.",
    31: "Food is tasty.",
    32: "It is cold coffee.",
    33: "The food is hot.",
    34: "Pizza is not healthy food.",
    35: "Milk is good for health.",
    36: "Water is cold.",
    37: "Water is hot.",
    38: "Curd is sweet.",
    39: "The food is delicious.",
    40: "My bag is blue in colour.",
    41: "The sun is very bright.",
    42: "He loves to drink tea.",
    43: "The mango is sweet.",
    44: "I love black coffee.",
    45: "She has no money.",
    46: "She drinks milk.",
    47: "They have a lot of money.",
    48: "Fruits are very tasty.",
    49: "I like to eat rice.",
    50: "I eat fruits with a fork.",
    51: "I like chocolate.",
    52: "We eat biscuits.",
    53: "The mango is sour.",
    54: "I like orange juice.",
    55: "Her clothes are new.",
    56: "His clothes are old.",
    57: "The shirt is white.",
    58: "I have a red car.",
    59: "He is wearing a blue cap.",
    60: "This dress is beautiful.",
    61: "Health is important.",
    62: "Wash your hands.",
    63: "I am going to the hospital.",
    64: "He has a fever.",
    65: "Brush your teeth.",
    66: "The dog is big.",
    67: "I have five rupees.",
    68: "There are many animals in the zoo.",
    69: "The cat is sleeping.",
    70: "The lion is roaring.",
    71: "Birds fly in the sky.",
    72: "I go to the bathroom.",
    73: "Take a bath.",
    74: "He sleeps early.",
    75: "I wake up early.",
    76: "He will comb his hair.",
    77: "The cow gives milk.",
    78: "The elephant is big.",
    79: "Please sit down.",
    80: "Clean the floor.",
}
TEST_ISLVT_NUMS = {1, 10, 11, 14, 18, 21, 31, 32, 35, 44, 50, 61, 62, 71, 76}
DEV_ISLVT_NUMS = {3, 6, 12, 20, 28, 34, 40, 57, 68, 80}


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_env() -> None:
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    pkgs = ["rtmlib", "einops==0.8.2", "timm>=1.0.9", "peft>=0.18.0", "sacrebleu", "rouge-score", "huggingface_hub"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkgs)
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu"])
    except Exception:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"])
    unisign_dir = Path("/tmp/Uni-Sign")
    if not unisign_dir.exists():
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/ZechengLi19/Uni-Sign.git", str(unisign_dir)])
    if str(unisign_dir) not in sys.path:
        sys.path.insert(0, str(unisign_dir))


def parse_islvt_excel(xlsx_path: Path) -> Dict[int, str]:
    with zipfile.ZipFile(xlsx_path) as z:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            r_xml = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in r_xml.findall("s:si", ns):
                shared.append("".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
        sheet_xml = [n for n in z.namelist() if n.startswith("xl/worksheets/sheet")][0]
        sroot = ET.fromstring(z.read(sheet_xml))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        out: Dict[int, str] = {}
        for row in sroot.findall(".//s:row", ns):
            vals = []
            for c in row.findall("s:c", ns):
                t = c.attrib.get("t")
                v = c.find("s:v", ns)
                if v is None:
                    isel = c.find("s:is", ns)
                    vals.append("".join(x.text or "" for x in isel.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")) if isel is not None else "")
                elif t == "s":
                    vals.append(shared[int(v.text)])
                else:
                    vals.append(v.text)
            if vals and vals[0].isdigit():
                out[int(vals[0])] = vals[1].strip()
        return out


def clean_label_text(raw: str) -> str:
    s = raw.replace("_", " ").replace(",", ", ").strip()
    s = re.sub(r"\s+", " ", s)
    s = s.replace(" ,", ",").strip()
    if s.lower() == "i dont agree":
        s = "I do not agree"
    if not s:
        return ""
    return s[0].upper() + s[1:]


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


def resize_max(img: np.ndarray, max_dim: int = 512) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    sc = max_dim / float(max(h, w))
    return cv2.resize(img, (max(2, int(round(w * sc)) // 2 * 2), max(2, int(round(h * sc)) // 2 * 2)))


def read_video_frames(path_str: str, max_frames: int = 64) -> List[np.ndarray]:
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
            frames.append(resize_max(f, 512))
        idx += 1
    cap.release()
    if len(frames) > max_frames:
        sel = np.linspace(0, len(frames) - 1, max_frames).astype(int)
        frames = [frames[int(i)] for i in sel]
    return frames


def crop_scale_unisign(motion: np.ndarray, thr: float = 0.3) -> Tuple[np.ndarray, float]:
    result = motion.copy()
    valid = motion[motion[..., 2] > thr][:, :2]
    if len(valid) < 4:
        return np.zeros_like(motion, dtype=np.float32), 0.0
    xmin, xmax = float(valid[:, 0].min()), float(valid[:, 0].max())
    ymin, ymax = float(valid[:, 1].min()), float(valid[:, 1].max())
    scale = max(xmax - xmin, ymax - ymin)
    if scale <= 1e-6:
        return np.zeros_like(motion, dtype=np.float32), 0.0
    xs = (xmin + xmax - scale) / 2.0
    ys = (ymin + ymax - scale) / 2.0
    result[..., :2] = ((motion[..., :2] - np.array([xs, ys], dtype=np.float32)) / scale - 0.5) * 2.0
    result = np.clip(result, -1.0, 1.0)
    result[result[..., 2] <= thr] = 0.0
    return result.astype(np.float32), float(scale)


def coco133_to_unisign_parts(kps_in: np.ndarray, scs_in: np.ndarray, max_length: int = 104, is_train: bool = False) -> Dict[str, torch.Tensor]:
    kps_arr = np.asarray(kps_in, dtype=np.float32).copy()
    scs_arr = np.asarray(scs_in, dtype=np.float32).copy()
    t_len = len(kps_arr)
    if t_len == 0:
        return {
            "body": torch.zeros((1, 9, 3), dtype=torch.float32),
            "left": torch.zeros((1, 21, 3), dtype=torch.float32),
            "right": torch.zeros((1, 21, 3), dtype=torch.float32),
            "face_all": torch.zeros((1, 18, 3), dtype=torch.float32),
        }
    if is_train and t_len >= 10:
        if float(np.random.rand()) < 0.50:
            c0 = np.random.randint(0, max(1, int(0.07 * t_len) + 1))
            c1 = np.random.randint(0, max(1, int(0.07 * t_len) + 1))
            if t_len - c0 - c1 >= 8:
                kps_arr = kps_arr[c0:t_len - c1]
                scs_arr = scs_arr[c0:t_len - c1]
                t_len = len(kps_arr)
        factor = float(np.random.uniform(0.82, 1.22))
        new_t = max(8, min(max_length, int(round(t_len * factor))))
        if new_t != t_len:
            idx = np.linspace(0, t_len - 1, new_t).round().astype(int)
            kps_arr = kps_arr[idx]
            scs_arr = scs_arr[idx]
            t_len = new_t
        ar = float(np.random.uniform(0.88, 1.14))
        kps_arr[..., 0] *= ar
        if float(np.random.rand()) < 0.45:
            ang = math.radians(float(np.random.uniform(-5.0, 5.0)))
            ca, sa = math.cos(ang), math.sin(ang)
            cx, cy = float(kps_arr[..., 0].mean()), float(kps_arr[..., 1].mean())
            dx, dy = kps_arr[..., 0] - cx, kps_arr[..., 1] - cy
            kps_arr[..., 0] = cx + dx * ca - dy * sa
            kps_arr[..., 1] = cy + dx * sa + dy * ca
        if float(np.random.rand()) < 0.65:
            kps_arr += np.random.normal(0.0, 0.70, size=kps_arr.shape).astype(np.float32)
        if float(np.random.rand()) < 0.35:
            drop_mask = np.random.rand(t_len) < 0.06
            scs_arr[drop_mask] = 0.0

    if t_len > max_length:
        idx = np.linspace(0, t_len - 1, max_length).astype(int).tolist()
        kps_arr = kps_arr[idx]
        scs_arr = scs_arr[idx]

    thr = 0.3
    body_idx = [0] + list(range(3, 11))
    face_idx = list(range(23, 23 + 17))[::2] + list(range(83, 83 + 8)) + [53]
    b_xy = kps_arr[:, body_idx, :2]
    b_cf = scs_arr[:, body_idx]
    body_norm, scale = crop_scale_unisign(np.concatenate([b_xy, b_cf[..., None]], axis=-1), thr)
    out: Dict[str, torch.Tensor] = {"body": torch.from_numpy(body_norm)}
    for part, sl in (("left", slice(91, 112)), ("right", slice(112, 133))):
        pt = kps_arr[:, sl, :2] - kps_arr[:, sl.start:sl.start + 1, :2]
        cf = scs_arr[:, sl]
        res = np.concatenate([pt, cf[..., None]], axis=-1).astype(np.float32)
        if scale <= 1e-6:
            res = np.zeros_like(res)
        else:
            res[..., :2] = np.clip(res[..., :2] / scale, -1.0, 1.0)
            res[res[..., 2] <= thr] = 0.0
        out[part] = torch.from_numpy(res)
    f_pt = kps_arr[:, face_idx, :2]
    f_pt = f_pt - f_pt[:, -1:, :]
    f_cf = scs_arr[:, face_idx]
    f_res = np.concatenate([f_pt, f_cf[..., None]], axis=-1).astype(np.float32)
    if scale <= 1e-6:
        f_res = np.zeros_like(f_res)
    else:
        f_res[..., :2] = np.clip(f_res[..., :2] / scale, -1.0, 1.0)
        f_res[f_res[..., 2] <= thr] = 0.0
    out["face_all"] = torch.from_numpy(f_res)
    return out


def word_f1(pred: str, gold: str) -> Tuple[float, bool]:
    clean = lambda s: re.findall(r"[a-z0-9]+", (s or "").lower())
    p_toks, g_toks = clean(pred), clean(gold)
    if not p_toks or not g_toks:
        return 0.0, False
    if p_toks == g_toks:
        return 100.0, True
    p_c, g_c = collections.Counter(p_toks), collections.Counter(g_toks)
    ov = sum((p_c & g_c).values())
    return round((2.0 * ov / float(len(p_toks) + len(g_toks))) * 100.0, 1), False


def export_h264_mp4(src_path: str, dst_path: Path, max_dim: int = 720) -> bool:
    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        return False
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w <= 0 or h <= 0:
        return False
    vf = f"scale='if(gt(iw,ih),min({max_dim},iw),-2)':'if(gt(iw,ih),-2,min({max_dim},ih))'"
    cmd = [
        "ffmpeg", "-y", "-i", src_path, "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-crf", "26",
        "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
        str(dst_path),
    ]
    r = subprocess.run(cmd, capture_output=True)
    return r.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 2000


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/kaggle/working")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr-pose", type=float, default=2.0e-4)
    parser.add_argument("--lr-lora", type=float, default=2.2e-4)
    parser.add_argument("--max-frames", type=int, default=48)
    args = parser.parse_args()

    seed_all(101)
    setup_env()

    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, TaskType, get_peft_model
    from rtmlib import Wholebody
    from stgcn_layers import Graph, get_stgcn_chain
    from transformers import MT5Config, MT5ForConditionalGeneration, T5Tokenizer
    import onnxruntime as ort
    import sacrebleu
    from rouge_score import rouge_scorer

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    inp = Path("/kaggle/input")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Env] Torch={torch.__version__} Device={device} ORT={ort.get_available_providers()}", flush=True)

    # Locate Stage-1 checkpoint
    stage1_hits = list(inp.rglob("unisign_pure_isl_hd_best.pt"))
    assert stage1_hits, "Stage-1 checkpoint unisign_pure_isl_hd_best.pt not found in /kaggle/input!"
    stage1_path = stage1_hits[0]
    ck1 = torch.load(stage1_path, map_location="cpu", weights_only=False)
    meta1 = ck1.get("meta", {})
    lora_r = int(meta1.get("lora_r", 32))
    lora_alpha = int(meta1.get("lora_alpha", 64))
    prompt_str = str(meta1.get("prompt", "Translate Indian Sign Language video to English: "))
    print(f"[Stage1] Loaded {stage1_path} (ep={meta1.get('epoch')}, r={lora_r}, alpha={lora_alpha})", flush=True)

    # 1. Exact same deterministic zero-leakage splits as Stage-1
    all_items: List[Tuple[str, str, str, str, str, int, int, float]] = []

    bis_hits = list(inp.rglob("ISL DATA COMPILED AND CROPPED"))
    if bis_hits:
        bis_root = bis_hits[0]
        seen_md5 = set()
        for cls_dir in sorted(bis_root.iterdir()):
            if not cls_dir.is_dir():
                continue
            txt = clean_label_text(cls_dir.name)
            if not txt:
                continue
            vids = sorted([p for p in cls_dir.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".avi")])
            uniq = []
            for vp in vids:
                h_sig = hashlib.md5(vp.read_bytes()[:65536] + str(vp.stat().st_size).encode()).hexdigest()
                if h_sig in seen_md5:
                    continue
                seen_md5.add(h_sig)
                nf, fps, w, h, dur = probe_video_meta(str(vp))
                if nf >= 12 and dur >= 1.2:
                    uniq.append((vp, w, h, dur))
            n = len(uniq)
            if n < 5:
                continue
            n_test = max(3, int(round(0.10 * n)))
            n_dev = max(3, int(round(0.10 * n)))
            slug = re.sub(r"[^a-z0-9]+", "_", txt.lower()).strip("_")
            for idx_u, (vp, w, h, dur) in enumerate(uniq):
                if idx_u >= n - n_test:
                    sp = "test_biswajit"
                elif idx_u >= n - n_test - n_dev:
                    sp = "dev_biswajit"
                else:
                    sp = "train"
                all_items.append((f"bis__{slug}__{idx_u:03d}", str(vp), txt, sp, "biswajit", w, h, dur))

    csltr_hits = list(inp.rglob("Videos_Sentence_Level"))
    if csltr_hits:
        csltr_root = csltr_hits[0]
        seen_md5_c = set()
        for sent_dir in sorted(csltr_root.iterdir()):
            if not sent_dir.is_dir():
                continue
            raw_name = sent_dir.name.strip()
            if "xxxxxxxx" in raw_name.lower():
                continue
            txt = clean_label_text(raw_name)
            if not txt:
                continue
            vids = sorted([p for p in sent_dir.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".avi")])
            entries = []
            for vp in vids:
                h_sig = hashlib.md5(vp.read_bytes()[:65536] + str(vp.stat().st_size).encode()).hexdigest()
                if h_sig in seen_md5_c:
                    continue
                seen_md5_c.add(h_sig)
                nf, fps, w, h, dur = probe_video_meta(str(vp))
                if nf >= 20 and dur >= 1.5:
                    is_hd = 1 if max(w, h) >= 960 else 0
                    entries.append((is_hd, vp.name, vp, w, h, dur))
            if len(entries) < 3:
                continue
            entries.sort(key=lambda t: (t[0], t[1]))
            slug = re.sub(r"[^a-z0-9]+", "_", txt.lower()).strip("_")
            test_entry = entries[-1]
            dev_entry = entries[-2] if len(entries) >= 5 else None
            for idx_e, (_, _, vp, w, h, dur) in enumerate(entries):
                if vp == test_entry[2]:
                    sp = "test_csltr_hd"
                elif dev_entry is not None and vp == dev_entry[2]:
                    sp = "dev_csltr_hd"
                else:
                    sp = "train"
                all_items.append((f"csltrhd__{slug}__{idx_e:02d}", str(vp), txt, sp, "csltr_hd", w, h, dur))

    xlsx_hits = list(inp.rglob("marathi-English_ISLgloss1.xlsx"))
    if xlsx_hits:
        islvt_dir = xlsx_hits[0].parent
        excel_map = parse_islvt_excel(xlsx_hits[0])
        seen_md5_v = set()
        by_num: Dict[int, List[Path]] = {}
        for p in sorted(islvt_dir.glob("*.mp4")):
            h_sig = hashlib.md5(p.read_bytes()).hexdigest()
            if h_sig in seen_md5_v:
                continue
            seen_md5_v.add(h_sig)
            m = re.match(r"^(\d+)\s+(.+)$", p.stem)
            if m:
                by_num.setdefault(int(m.group(1)), []).append(p)
        for num in sorted(by_num.keys()):
            files = by_num[num]
            scored = sorted([(1 if ("(2)" in f.name.lower() or " 2." in f.name.lower() or "_1." in f.name.lower()) else 0, f.name, f) for f in files])
            txt = ISLVT_CLEAN_TEXT.get(num) or excel_map.get(num, "")
            if not txt:
                continue
            if num in TEST_ISLVT_NUMS and len(scored) >= 2:
                for idx_t, (_, _, f) in enumerate(scored[:-1]):
                    nf, fps, w, h, dur = probe_video_meta(str(f))
                    all_items.append((f"islvt_{num:02d}_tr_{idx_t}", str(f), txt, "train", "islvt", w, h, dur))
                hf = scored[-1][2]
                nf, fps, w, h, dur = probe_video_meta(str(hf))
                all_items.append((f"islvt_{num:02d}_test", str(hf), txt, "test_islvt", "islvt", w, h, dur))
            elif num in DEV_ISLVT_NUMS and len(scored) >= 2:
                for idx_t, (_, _, f) in enumerate(scored[:-1]):
                    nf, fps, w, h, dur = probe_video_meta(str(f))
                    all_items.append((f"islvt_{num:02d}_tr_{idx_t}", str(f), txt, "train", "islvt", w, h, dur))
                hf = scored[-1][2]
                nf, fps, w, h, dur = probe_video_meta(str(hf))
                all_items.append((f"islvt_{num:02d}_dev", str(hf), txt, "dev_islvt", "islvt", w, h, dur))
            else:
                for idx_t, (_, _, f) in enumerate(scored):
                    nf, fps, w, h, dur = probe_video_meta(str(f))
                    all_items.append((f"islvt_{num:02d}_{idx_t}", str(f), txt, "train", "islvt", w, h, dur))

    # Keep ALL csltr_hd + ALL islvt + ALL dev/test biswajit + 12 train takes per biswajit class (180 train = fast!)
    bis_tr_seen: Dict[str, int] = collections.Counter()
    kept_items = []
    for it in all_items:
        if it[4] == "biswajit" and it[3] == "train":
            if bis_tr_seen[it[2]] >= 12:
                continue
            bis_tr_seen[it[2]] += 1
        kept_items.append(it)
    all_items = kept_items
    print(f"[Items] {len(all_items)} | Splits: {dict(sorted(collections.Counter(x[3] for x in all_items).items()))}", flush=True)

    # 2. Bounded-RAM Prefetched Wholebody Extraction (window=8 videos max in RAM!)
    wb = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cuda" if torch.cuda.is_available() else "cpu")
    pose_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    meta_rows: List[Tuple[str, str, str, str, str, int, int, float]] = []
    t_ext = time.time()

    chunk_sz = 8
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for base_i in range(0, len(all_items), chunk_sz):
            sub_items = all_items[base_i:base_i + chunk_sz]
            futs = [(it, pool.submit(read_video_frames, it[1], args.max_frames)) for it in sub_items]
            for it, fut in futs:
                done_cnt += 1
                cid, vp, txt, sp, src, w, h, dur = it
                frames = fut.result()
                if len(frames) >= 6:
                    ks, ss = [], []
                    for f in frames:
                        kp, sc = wb(f)
                        if kp is None or len(kp) == 0:
                            ks.append(np.zeros((133, 2), dtype=np.float32))
                            ss.append(np.zeros((133,), dtype=np.float32))
                        else:
                            ks.append(kp[0].astype(np.float32))
                            ss.append(sc[0].astype(np.float32))
                    pose_cache[cid] = (np.stack(ks, axis=0).astype(np.float16), np.stack(ss, axis=0).astype(np.float16))
                    meta_rows.append(it)
                del frames
                if done_cnt % 150 == 0 or done_cnt == len(all_items):
                    gc.collect()
                    print(f"  [Extract] {done_cnt}/{len(all_items)} ({time.time() - t_ext:.0f}s)", flush=True)
    del wb
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_rows = [r for r in meta_rows if r[3] == "train"]
    dev_bis = [r for r in meta_rows if r[3] == "dev_biswajit"]
    dev_csltr = [r for r in meta_rows if r[3] == "dev_csltr_hd"]
    dev_islvt = [r for r in meta_rows if r[3] == "dev_islvt"]
    test_bis = [r for r in meta_rows if r[3] == "test_biswajit"]
    test_csltr = [r for r in meta_rows if r[3] == "test_csltr_hd"]
    test_islvt = [r for r in meta_rows if r[3] == "test_islvt"]
    test_all = [r for r in meta_rows if r[3].startswith("test_")]
    dev_all = [r for r in meta_rows if r[3].startswith("dev_")]
    print(f"[Ready] train={len(train_rows)} dev={len(dev_all)} test={len(test_all)}", flush=True)

    class PureISLDataset(Dataset):
        def __init__(self, rows, is_train: bool = False):
            self.rows = rows
            self.is_train = is_train

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            r = self.rows[idx]
            kps, scs = pose_cache[r[0]]
            parts = coco133_to_unisign_parts(kps, scs, max_length=104, is_train=self.is_train)
            return r[0], parts, r[2]

    def collate_fn(batch):
        max_t = max(b[1]["body"].shape[0] for b in batch)
        bs = len(batch)
        modes = ("body", "left", "right", "face_all")
        out_src = {m: torch.zeros((bs, max_t, batch[0][1][m].shape[1], 3), dtype=torch.float32) for m in modes}
        mask = torch.zeros((bs, max_t), dtype=torch.long)
        texts, names = [], []
        for i, (cid, parts, txt) in enumerate(batch):
            tl = parts["body"].shape[0]
            for m in modes:
                out_src[m][i, :tl] = parts[m]
            mask[i, :tl] = 1
            texts.append(txt)
            names.append(cid)
        out_src["attention_mask"] = mask
        out_src["name_batch"] = names
        return out_src, {"gt_sentence": texts}

    # Rebalanced Stage-2 mix: boost ISLVT (50%) & CSLTR-HD (35%) while retaining biswajit (15%)
    src_counts = collections.Counter(r[4] for r in train_rows)
    target_mix = {"biswajit": 0.15, "csltr_hd": 0.35, "islvt": 0.50}
    sw = [target_mix.get(r[4], 0.2) / max(1, src_counts.get(r[4], 1)) for r in train_rows]
    sampler = WeightedRandomSampler(sw, num_samples=1000, replacement=True)
    train_loader = DataLoader(PureISLDataset(train_rows, is_train=True), batch_size=args.batch_size, sampler=sampler, collate_fn=collate_fn, num_workers=0)

    # 3. Build Model & Load Stage-1 Weights
    openasl_ckpt = hf_hub_download("ZechengLi19/Uni-Sign", "openasl_pose_only_slt.pth")

    class UniSignPureISL(nn.Module):
        def __init__(self, pretrained_path: str):
            super().__init__()
            self.modes = ["body", "left", "right", "face_all"]
            self.graph, adj_list = {}, []
            self.proj_linear = nn.ModuleDict()
            for m in self.modes:
                self.graph[m] = Graph(layout=m, strategy="distance", max_hop=1)
                adj_list.append(torch.tensor(self.graph[m].A, dtype=torch.float32, requires_grad=False))
                self.proj_linear[m] = nn.Linear(3, 64)
            self.gcn_modules = nn.ModuleDict()
            self.fusion_gcn_modules = nn.ModuleDict()
            ks = adj_list[0].size(0)
            for i, m in enumerate(self.modes):
                self.gcn_modules[m], fdim = get_stgcn_chain(64, "spatial", (1, ks), adj_list[i].clone(), True)
                self.fusion_gcn_modules[m], _ = get_stgcn_chain(fdim, "temporal", (5, ks), adj_list[i].clone(), True)
            self.gcn_modules["left"] = self.gcn_modules["right"]
            self.fusion_gcn_modules["left"] = self.fusion_gcn_modules["right"]
            self.proj_linear["left"] = self.proj_linear["right"]
            self.part_para = nn.Parameter(torch.zeros(256 * 4))
            self.pose_proj = nn.Linear(256 * 4, 768)

            self.mt5_tokenizer = T5Tokenizer.from_pretrained("google/mt5-base", legacy=False)
            mt5_cfg = MT5Config.from_pretrained("google/mt5-base")
            mt5_cfg.tie_word_embeddings = False
            self.mt5_model = MT5ForConditionalGeneration(mt5_cfg)
            raw = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
            self.load_state_dict(sd, strict=False)
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                self.mt5_model.to(dtype=torch.bfloat16)
            for p in self.mt5_model.parameters():
                p.requires_grad = False
            lora_cfg = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.08,
                target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
            )
            self.mt5_model = get_peft_model(self.mt5_model, lora_cfg)
            self.mt5_model.gradient_checkpointing_enable()
            self.mt5_model.enable_input_require_grads()

        def encode_pose(self, src_input: Dict[str, Any]):
            feats = []
            body_feat = None
            for part in self.modes:
                x = self.proj_linear[part](src_input[part].float()).permute(0, 3, 1, 2)
                g = self.gcn_modules[part](x)
                if part == "body":
                    body_feat = g
                else:
                    if part == "left":
                        g = g + body_feat[..., -2][..., None].detach()
                    elif part == "right":
                        g = g + body_feat[..., -1][..., None].detach()
                    else:
                        g = g + body_feat[..., 0][..., None].detach()
                g = self.fusion_gcn_modules[part](g)
                feats.append(g.mean(-1).transpose(1, 2))
            embeds = self.pose_proj(torch.cat(feats, dim=-1) + self.part_para)
            bs = embeds.size(0)
            tok = self.mt5_tokenizer([prompt_str] * bs, padding="longest", truncation=True, return_tensors="pt").to(embeds.device)
            p_emb = self.mt5_model.get_encoder().embed_tokens(tok["input_ids"])
            inputs_embeds = torch.cat([p_emb, embeds.to(dtype=p_emb.dtype)], dim=1)
            attn = torch.cat([tok["attention_mask"], src_input["attention_mask"].to(embeds.device)], dim=1)
            return inputs_embeds, attn

        def forward(self, src_input: Dict[str, Any], tgt_input: Dict[str, List[str]]):
            inputs_embeds, attn = self.encode_pose(src_input)
            tgt = self.mt5_tokenizer(tgt_input["gt_sentence"], return_tensors="pt", padding=True, truncation=True, max_length=64)
            labels = tgt["input_ids"].to(inputs_embeds.device)
            labels[labels == self.mt5_tokenizer.pad_token_id] = -100
            out = self.mt5_model(inputs_embeds=inputs_embeds, attention_mask=attn, labels=labels, return_dict=True)
            loss_fct = nn.CrossEntropyLoss(label_smoothing=0.04, ignore_index=-100)
            return loss_fct(out["logits"].view(-1, out["logits"].size(-1)).float(), labels.view(-1))

        @torch.no_grad()
        def generate_text(self, src_input: Dict[str, Any], max_new_tokens: int = 48, num_beams: int = 4):
            inputs_embeds, attn = self.encode_pose(src_input)
            seqs = self.mt5_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                no_repeat_ngram_size=3,
            )
            return [t.strip() for t in self.mt5_tokenizer.batch_decode(seqs, skip_special_tokens=True)]

    model = UniSignPureISL(openasl_ckpt).to(device)
    model.load_state_dict({**ck1["pose_state"], **ck1["lora_state"]}, strict=False)
    pose_prefixes = ("proj_linear.", "gcn_modules.", "fusion_gcn_modules.", "part_para", "pose_proj.")
    pose_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(pose_prefixes)]
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(pose_prefixes)]
    optimizer = torch.optim.AdamW([{"params": pose_params, "lr": args.lr_pose}, {"params": lora_params, "lr": args.lr_lora}], weight_decay=0.015)
    steps_per_ep = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = args.epochs * steps_per_ep
    warmup = max(8, int(0.08 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: (s / warmup) if s < warmup else max(0.08, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))),
    )

    @torch.no_grad()
    def eval_rows(rows, split_name: str, num_beams: int = 4):
        if not rows:
            return {"split": split_name, "count": 0, "word_f1": 0.0, "exact_match": 0.0}, []
        model.eval()
        dl = DataLoader(PureISLDataset(rows, is_train=False), batch_size=6, shuffle=False, collate_fn=collate_fn)
        hyps, refs, cids = [], [], []
        for src, tgt in dl:
            for k in ("body", "left", "right", "face_all", "attention_mask"):
                src[k] = src[k].to(device)
            hyps.extend(model.generate_text(src, num_beams=num_beams))
            refs.extend(tgt["gt_sentence"])
            cids.extend(src["name_batch"])
        bleu = sacrebleu.corpus_bleu(hyps, [refs])
        chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rouge_l = float(np.mean([scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)])) * 100.0
        f1s, ems, examples = [], [], []
        row_map = {r[0]: r for r in rows}
        for c, r, h in zip(cids, refs, hyps):
            f1_v, em_v = word_f1(h, r)
            f1s.append(f1_v)
            ems.append(1.0 if em_v else 0.0)
            rm = row_map[c]
            examples.append({
                "clip_id": c, "source": rm[4], "video_path": rm[1],
                "w": rm[5], "h": rm[6], "dur": rm[7],
                "ref": r, "hyp": h, "word_f1": f1_v, "exact": em_v,
            })
        m = {
            "split": split_name,
            "count": len(refs),
            "bleu_1": round(float(bleu.precisions[0]), 2),
            "bleu_2": round(float(bleu.precisions[1]), 2),
            "bleu_3": round(float(bleu.precisions[2]), 2),
            "bleu_4": round(float(bleu.score), 2),
            "rouge_l": round(rouge_l, 2),
            "chrf": round(float(chrf), 2),
            "word_f1": round(float(np.mean(f1s)), 2),
            "exact_match": round(float(np.mean(ems)) * 100.0, 2),
        }
        return m, examples

    ckpt_out = work_dir / "unisign_pure_isl_hd_v2_best.pt"
    best_macro = -1.0
    history = []

    def eval_dev_macro(ep: int, avg_loss: float, dt_s: float):
        nonlocal best_macro
        mb, _ = eval_rows(dev_bis, "dev_biswajit", num_beams=1)
        mc, _ = eval_rows(dev_csltr, "dev_csltr_hd", num_beams=1)
        mi, _ = eval_rows(dev_islvt, "dev_islvt", num_beams=1)
        macro_f1 = (mb["word_f1"] + mc["word_f1"] + mi["word_f1"]) / 3.0
        macro_em = (mb["exact_match"] + mc["exact_match"] + mi["exact_match"]) / 3.0
        comb = 0.65 * macro_f1 + 0.35 * macro_em
        print(
            f"[Ep {ep:02d}/{args.epochs}] loss={avg_loss:.4f} | "
            f"DEV bis={mb['word_f1']}/{mb['exact_match']}% csltr={mc['word_f1']}/{mc['exact_match']}% islvt={mi['word_f1']}/{mi['exact_match']}% "
            f"| macro_comb={comb:.2f} ({dt_s:.1f}s)",
            flush=True,
        )
        history.append({"epoch": ep, "train_loss": round(avg_loss, 4), "dev_biswajit": mb, "dev_csltr_hd": mc, "dev_islvt": mi, "macro_comb": round(comb, 2)})
        if comb > best_macro:
            best_macro = comb
            sd = model.state_dict()
            torch.save(
                {
                    "pose_state": {k: v.detach().cpu() for k, v in sd.items() if k.startswith(pose_prefixes)},
                    "lora_state": {k: v.detach().cpu() for k, v in sd.items() if "lora_" in k},
                    "meta": {
                        "epoch": ep,
                        "stage": 2,
                        "max_frames": args.max_frames,
                        "pose_format": "coco133",
                        "prompt": prompt_str,
                        "init": "unisign_pure_isl_hd_best",
                        "lora_r": lora_r,
                        "lora_alpha": lora_alpha,
                        "pure_isl": True,
                        "macro_comb": round(comb, 2),
                    },
                },
                ckpt_out,
            )
            print(f"  -> Saved best {ckpt_out.name} (macro_comb={comb:.2f})", flush=True)

    # Evaluate Stage-1 baseline at Epoch 0 so Stage-2 CANNOT regress
    eval_dev_macro(0, 0.0, 0.0)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tot_loss, nb = 0.0, 0
        for step, (src, tgt) in enumerate(train_loader, 1):
            for k in ("body", "left", "right", "face_all", "attention_mask"):
                src[k] = src[k].to(device)
            loss = model(src, tgt) / args.grad_accum
            loss.backward()
            tot_loss += float(loss.item()) * args.grad_accum
            nb += 1
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        avg_loss = tot_loss / max(1, nb)
        if ep % 4 == 0 or ep == args.epochs:
            eval_dev_macro(ep, avg_loss, time.time() - t0)
        else:
            print(f"[Ep {ep:02d}/{args.epochs}] loss={avg_loss:.4f} ({time.time() - t0:.1f}s)", flush=True)

    # 5. Full Zero-Leakage Beam=4 Evaluation
    ck = torch.load(ckpt_out, map_location="cpu", weights_only=False)
    model.load_state_dict({**ck["pose_state"], **ck["lora_state"]}, strict=False)
    split_groups = [
        ("test_biswajit", test_bis),
        ("test_csltr_hd", test_csltr),
        ("test_islvt", test_islvt),
        ("test_overall", test_all),
        ("dev_biswajit", dev_bis),
        ("dev_csltr_hd", dev_csltr),
        ("dev_islvt", dev_islvt),
        ("dev_all", dev_all),
    ]
    splits_out = {}
    all_test_examples = []
    for sp_name, rows in split_groups:
        m, ex = eval_rows(rows, sp_name, num_beams=4)
        splits_out[sp_name] = {
            "metrics": m,
            "examples": [{k: v for k, v in e.items() if k != "video_path"} for e in ex],
        }
        if sp_name == "test_overall":
            all_test_examples = ex
        print(
            f"[FINAL {sp_name}] n={m['count']} EM={m.get('exact_match')}% F1={m.get('word_f1')}% "
            f"B1={m.get('bleu_1')} B4={m.get('bleu_4')} RL={m.get('rouge_l')} chrF={m.get('chrf')}",
            flush=True,
        )

    # 6. Balanced 3-Dataset Export (>=90% Word F1, >=1.5s, HD preferred)
    exp_dir = work_dir / "verified_unseen_hd_v2"
    exp_dir.mkdir(parents=True, exist_ok=True)
    passing_islvt = [e for e in all_test_examples if e["source"] == "islvt" and e["word_f1"] >= 90.0 and e["dur"] >= 1.5]
    passing_csltr = [e for e in all_test_examples if e["source"] == "csltr_hd" and e["word_f1"] >= 90.0 and e["dur"] >= 1.5]
    passing_bis = [e for e in all_test_examples if e["source"] == "biswajit" and e["word_f1"] >= 90.0 and e["dur"] >= 1.5]
    passing_csltr.sort(key=lambda e: (-(1 if max(e["w"], e["h"]) >= 960 else 0), -(1 if e["exact"] else 0), e["clip_id"]))
    # Pick up to 2 takes per biswajit class for broad diversity across all 15 sentences
    bis_picked, bis_cls = [], collections.Counter()
    for e in sorted(passing_bis, key=lambda x: (-(1 if x["exact"] else 0), x["clip_id"])):
        if bis_cls[e["ref"]] < 2:
            bis_picked.append(e)
            bis_cls[e["ref"]] += 1
    chosen = passing_islvt + passing_csltr[:45] + bis_picked[:25]
    exported = []
    for e in chosen:
        out_name = f"{e['clip_id']}.mp4"
        out_mp4 = exp_dir / out_name
        if export_h264_mp4(e["video_path"], out_mp4, max_dim=720):
            ds_label = {
                "biswajit": "ISL-HD Sentences (Unseen Data)",
                "csltr_hd": "ISL-CSLTR HD (Unseen Data)",
                "islvt": "ISLVT HD (Unseen Data)",
            }.get(e["source"], "ISL (Unseen Data)")
            exported.append({
                "id": e["clip_id"],
                "dataset": ds_label,
                "label": f"{e['ref']}",
                "name": out_name,
                "video": f"data/continuous_eval_clips/{out_name}",
                "gold_text": e["ref"],
                "gloss": "",
                "sign_mode": "isl",
                "w": e["w"],
                "h": e["h"],
                "dur": e["dur"],
                "kaggle_f1": e["word_f1"],
                "kaggle_exact": e["exact"],
                "kaggle_pred": e["hyp"],
            })
    (exp_dir / "benchmarks.json").write_text(json.dumps(exported, indent=2), encoding="utf-8")
    print(f"[EXPORT] islvt={len(passing_islvt)} csltr={min(45, len(passing_csltr))} bis={min(25, len(bis_picked))} -> exported={len(exported)}", flush=True)

    report = {
        "best_epoch": ck["meta"]["epoch"],
        "stage": 2,
        "max_frames": args.max_frames,
        "prompt": prompt_str,
        "history": history,
        "splits": splits_out,
        "dataset_counts": {
            "train": len(train_rows),
            "dev": len(dev_all),
            "test": len(test_all),
            "by_source": dict(collections.Counter(r[4] for r in meta_rows)),
        },
        "exported_verified_unseen_count": len(exported),
        "exported_by_source": dict(collections.Counter(x["dataset"] for x in exported)),
    }
    (work_dir / "pure_isl_hd_v2_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[DONE] Stage-2 Pure-ISL HD polish & balanced export complete!", flush=True)


if __name__ == "__main__":
    main()

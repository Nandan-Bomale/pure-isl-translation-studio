"""Kaggle GPU Training: Native COCO-133 Uni-Sign (OpenASL ST-GCN + mT5-base + LoRA) for Continuous ISL.

Key advantages over previous MediaPipe-adapter runs:
  1. Uses rtmlib Wholebody COCO-133 keypoints matching openasl_pose_only_slt.pth pretraining geometry 1:1.
  2. Preserves full 18-pt facial expression, ears, shoulders, elbows, wrists, and both 21-pt hands.
  3. Combines three real continuous ISL datasets with balanced domain sampling (no domain drowning):
       - ISL-CSLTR (drblack00): ~682 multi-signer conversational clips, holding out Signer '2' strictly for test.
       - ISLVT (manojkumarcs28): 147 unique everyday sentence MP4s, holding out take-2 of 15 test & 10 dev sentences.
       - iSign Stage-2 (inferno12123): video-disjoint continuous educational/news clips.
  4. Exports held-out CSLTR Signer '2' test MP4 clips alongside checkpoint & eval JSON for local UI verification.
"""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


ISLVT_CLEAN_TEXT: Dict[int, str] = {
    1: "Hello, how are you?",
    2: "Welcome home.",
    3: "The family is big.",
    4: "Mother cooks food.",
    5: "The boy is short.",
    6: "The girl is hungry.",
    7: "The marriage is today.",
    8: "Aunty is watering plants.",
    9: "Uncle gets fruits.",
    10: "Grandfather is sick.",
    11: "Grandmother is going to the market.",
    12: "Grandmother will go to the market.",
    13: "Grandmother had gone to the market.",
    14: "The baby is cute.",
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
    40: "My bag is blue in colour.",
    41: "The dress is green.",
    43: "Black eyes.",
    44: "I love black coffee.",
    45: "She has no money.",
    46: "Apples are nutritious.",
    47: "Cheese toppings are good.",
    48: "He drinks too much.",
    49: "She lives life like a queen.",
    50: "I eat fruits with a fork.",
    51: "The cup is white in colour.",
    52: "Cereals have protein.",
    53: "Water is cold.",
    54: "Cookies are stale.",
    55: "Cookies are fresh.",
    56: "Clothes are old.",
    57: "The shirt is white.",
    58: "Pants are old.",
    59: "Socks are torn.",
    60: "Shoes are dirty.",
    61: "Health is important.",
    62: "Wash your hands.",
    63: "I have to give her ten rupees.",
    64: "Dollars are American currency.",
    65: "There are too many coins.",
    66: "What is the cost of tickets?",
    67: "I have five paisa.",
    68: "There are many animals in the zoo.",
    69: "A cat is a pet animal.",
    70: "A dog is a pet animal.",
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

TEST_ISLVT_NUMS = {1, 10, 11, 14, 18, 21, 31, 32, 35, 44, 50, 61, 62, 71, 76}
DEV_ISLVT_NUMS = {3, 6, 12, 20, 28, 34, 40, 57, 68, 80}

CSLTR_EXPORT_TEST_SENTENCES = {
    "Are you free today",
    "Bring water for me",
    "Can i help you",
    "Comb your hair",
    "Do not hurt me",
    "Do not worry",
    "He came by train",
    "He is going into the room",
    "I am sitting in the class",
    "I was in college yesterday",
    "What is your name",
    "Where are you from",
}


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


def natural_sort_key(p: Path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", p.name)]


def resize_max(img: np.ndarray, max_dim: int = 640) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    sc = float(max_dim) / float(max(h, w))
    return cv2.resize(img, (max(2, int(round(w * sc)) // 2 * 2), max(2, int(round(h * sc)) // 2 * 2)))


def read_video_frames(path_str: str, stride: int = 3, max_frames: int = 44) -> List[np.ndarray]:
    cap = cv2.VideoCapture(path_str)
    frames = []
    idx = 0
    while cap.isOpened():
        ret, f = cap.read()
        if not ret:
            break
        if (idx % max(1, stride)) == 0:
            frames.append(resize_max(f, 512))
        idx += 1
    cap.release()
    if len(frames) > max_frames:
        sel = np.linspace(0, len(frames) - 1, max_frames).astype(int)
        frames = [frames[i] for i in sel]
    return frames


def read_image_folder_frames(folder_str: str, max_frames: int = 44) -> List[np.ndarray]:
    imgs = sorted([p for p in Path(folder_str).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")], key=natural_sort_key)
    if len(imgs) > max_frames:
        sel = np.linspace(0, len(imgs) - 1, max_frames).astype(int)
        imgs = [imgs[i] for i in sel]
    frames = []
    for p in imgs:
        f = cv2.imread(str(p))
        if f is not None:
            frames.append(resize_max(f, 512))
    return frames


_WORKER_WB = None


def _init_cpu_worker():
    global _WORKER_WB
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    from rtmlib import Wholebody
    _WORKER_WB = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cpu")


def _extract_item_worker(item: Tuple[str, str, str, int]) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray]]:
    cid, kind, path_s, stride = item
    frames = read_image_folder_frames(path_s) if kind == "imgdir" else read_video_frames(path_s, stride=stride)
    if len(frames) < 4:
        return cid, None, None
    kps, scs = [], []
    for f in frames:
        kp, sc = _WORKER_WB(f)
        if kp is None or len(kp) == 0:
            kps.append(np.zeros((133, 2), dtype=np.float16))
            scs.append(np.zeros((133,), dtype=np.float16))
        else:
            kps.append(kp[0].astype(np.float16))
            scs.append(sc[0].astype(np.float16))
    return cid, np.stack(kps, axis=0), np.stack(scs, axis=0)


def crop_scale_unisign(motion: np.ndarray, thr: float = 0.3) -> Tuple[np.ndarray, float]:
    result = motion.copy()
    valid_coords = motion[motion[..., 2] > thr][:, :2]
    if len(valid_coords) < 4:
        return np.zeros(motion.shape, dtype=np.float32), 0.0
    xmin, xmax = float(valid_coords[:, 0].min()), float(valid_coords[:, 0].max())
    ymin, ymax = float(valid_coords[:, 1].min()), float(valid_coords[:, 1].max())
    scale = max(xmax - xmin, ymax - ymin)
    if scale <= 1e-6:
        return np.zeros(motion.shape, dtype=np.float32), 0.0
    xs = (xmin + xmax - scale) / 2.0
    ys = (ymin + ymax - scale) / 2.0
    result[..., :2] = (motion[..., :2] - np.array([xs, ys], dtype=np.float32)) / scale
    result[..., :2] = (result[..., :2] - 0.5) * 2.0
    result = np.clip(result, -1.0, 1.0)
    result[result[..., 2] <= thr] = 0.0
    return result.astype(np.float32), float(scale)


def coco133_to_unisign_parts(
    kps_in: np.ndarray,
    scs_in: np.ndarray,
    max_length: int = 160,
    is_train: bool = False,
) -> Dict[str, torch.Tensor]:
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

    # Training augmentations: speed jitter, aspect ratio scaling, slight coordinate noise
    if is_train and t_len >= 8:
        factor = float(np.random.uniform(0.82, 1.18))
        new_t = max(6, min(max_length, int(round(t_len * factor))))
        if new_t != t_len:
            idx = np.linspace(0, t_len - 1, new_t).round().astype(int)
            kps_arr = kps_arr[idx]
            scs_arr = scs_arr[idx]
            t_len = new_t
        ar = float(np.random.uniform(0.88, 1.14))
        kps_arr[..., 0] *= ar
        if float(np.random.rand()) < 0.7:
            kps_arr += np.random.normal(0.0, 0.8, size=kps_arr.shape).astype(np.float32)

    if t_len > max_length:
        if is_train:
            idx = sorted(np.random.choice(t_len, size=max_length, replace=False).tolist())
        else:
            idx = np.linspace(0, t_len - 1, max_length).astype(int).tolist()
        kps_arr = kps_arr[idx]
        scs_arr = scs_arr[idx]
        t_len = len(kps_arr)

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


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/kaggle/working")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lr-pose", type=float, default=4.0e-4)
    parser.add_argument("--lr-lora", type=float, default=3.5e-4)
    args = parser.parse_args()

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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Env] Torch={torch.__version__}, Device={device}, ORT={ort.get_available_providers()}", flush=True)

    # Probe rtmlib GPU speed vs spawn-safe CPU fallback (run CPU warmup to cache ONNX weights first)
    use_gpu_ort = False
    _wb_warm = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cpu")
    del _wb_warm
    if "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            wb_test = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cuda")
            dummy = np.zeros((360, 512, 3), dtype=np.uint8)
            wb_test(dummy)
            t0 = time.time()
            for _ in range(10):
                wb_test(dummy)
            ms = (time.time() - t0) * 100.0
            print(f"[ORT-CUDA] Benchmark: {ms:.1f} ms/frame", flush=True)
            if ms < 50.0:
                use_gpu_ort = True
            else:
                del wb_test
        except Exception as e:
            print(f"[ORT-CUDA] Unavailable, falling back to multi-core spawn CPU: {e}", flush=True)

    inp = Path("/kaggle/input")

    # 1. Discover ISL-CSLTR (drblack00)
    csltr_items = []
    csltr_export = []
    fsl_dirs = list(inp.rglob("Frames_Sentence_Level"))
    if fsl_dirs:
        fsl_root = fsl_dirs[0]
        print(f"[CSLTR] Found {fsl_root}", flush=True)
        for sent_dir in sorted([d for d in fsl_root.iterdir() if d.is_dir()]):
            sent_text = sent_dir.name.strip()
            sent_text = sent_text[0].upper() + sent_text[1:] if sent_text else ""
            subdirs = sorted([d for d in sent_dir.iterdir() if d.is_dir()], key=natural_sort_key)
            if not subdirs:
                continue
            names = [d.name for d in subdirs]
            test_dir = next((d for d in subdirs if d.name == "2"), subdirs[0])
            rem = [d for d in subdirs if d != test_dir]
            dev_dir = next((d for d in rem if d.name == "1"), rem[0] if rem else None)
            for sd in subdirs:
                sp = "test_csltr" if sd == test_dir else ("dev_csltr" if sd == dev_dir else "train")
                cid = f"csltr__{sent_dir.name.replace(' ', '_')}__{sd.name}"
                csltr_items.append((cid, "imgdir", str(sd), 1, sent_text, sp, "csltr"))
                if sp == "test_csltr" and sent_text in CSLTR_EXPORT_TEST_SENTENCES:
                    csltr_export.append((cid, str(sd), sent_text))
    print(f"[CSLTR] Total clips: {len(csltr_items)} (export test mp4s: {len(csltr_export)})", flush=True)

    # Export held-out CSLTR Signer '2' clips as MP4s so local UI can play and verify them
    csltr_mp4_dir = work_dir / "csltr_test_clips"
    csltr_mp4_dir.mkdir(parents=True, exist_ok=True)
    exported_meta = []
    for cid, sd_str, sent_text in csltr_export[:12]:
        imgs = sorted([p for p in Path(sd_str).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")], key=natural_sort_key)
        if not imgs:
            continue
        f0 = cv2.imread(str(imgs[0]))
        h, w = f0.shape[:2]
        out_mp4 = csltr_mp4_dir / f"{cid}.mp4"
        raw_mp4 = csltr_mp4_dir / f"_tmp_{cid}.mp4"
        vw = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
        for im_p in imgs:
            im = cv2.imread(str(im_p))
            if im is not None:
                vw.write(im)
        vw.release()
        subprocess.run(["ffmpeg", "-y", "-i", str(raw_mp4), "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)], capture_output=True)
        raw_mp4.unlink(missing_ok=True)
        if out_mp4.exists():
            exported_meta.append({"id": cid, "name": out_mp4.name, "gold_text": sent_text, "dataset": "ISL-CSLTR (Unseen Signer)"})
    (csltr_mp4_dir / "benchmarks.json").write_text(json.dumps(exported_meta, indent=2), encoding="utf-8")

    # 2. Discover ISLVT (manojkumarcs28)
    islvt_items = []
    xlsx_hits = list(inp.rglob("marathi-English_ISLgloss1.xlsx"))
    if xlsx_hits:
        islvt_dir = xlsx_hits[0].parent
        excel_map = parse_islvt_excel(xlsx_hits[0])
        seen_md5 = set()
        by_num: Dict[int, List[Path]] = {}
        for p in sorted(islvt_dir.glob("*.mp4")):
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h in seen_md5:
                continue
            seen_md5.add(h)
            m = re.match(r"^(\d+)\s+(.+)$", p.stem)
            if m:
                by_num.setdefault(int(m.group(1)), []).append(p)
        for num, files in sorted(by_num.items()):
            txt = ISLVT_CLEAN_TEXT.get(num) or excel_map.get(num, "")
            if not txt:
                continue
            scored = sorted([(1 if ("(2)" in f.name.lower() or " 2." in f.name.lower() or "_1." in f.name.lower()) else 0, f.name, f) for f in files])
            if num in TEST_ISLVT_NUMS and len(scored) >= 2:
                held = scored[-1][2]
                for _, _, f in scored[:-1]:
                    islvt_items.append((f"islvt_{num:02d}_tr_{f.stem}", "mp4", str(f), 2, txt, "train", "islvt"))
                islvt_items.append((f"islvt_{num:02d}_test", "mp4", str(held), 2, txt, "test_islvt", "islvt"))
            elif num in DEV_ISLVT_NUMS and len(scored) >= 2:
                held = scored[-1][2]
                for _, _, f in scored[:-1]:
                    islvt_items.append((f"islvt_{num:02d}_tr_{f.stem}", "mp4", str(f), 2, txt, "train", "islvt"))
                islvt_items.append((f"islvt_{num:02d}_dev", "mp4", str(held), 2, txt, "dev_islvt", "islvt"))
            else:
                for idx_f, (_, _, f) in enumerate(scored):
                    islvt_items.append((f"islvt_{num:02d}_{idx_f}", "mp4", str(f), 2, txt, "train", "islvt"))
    print(f"[ISLVT] Total unique clips: {len(islvt_items)}", flush=True)

    # 3. Discover iSign Stage 2 (inferno12123)
    isign_items = []
    tr_csvs = [p for p in inp.rglob("train.csv") if (p.parent / "videos").exists()]
    if tr_csvs:
        isign_root = tr_csvs[0].parent
        vid_dir = isign_root / "videos"
        val_df = pd.read_csv(isign_root / "val.csv")
        test_df = pd.read_csv(isign_root / "test.csv")
        train_df = pd.read_csv(isign_root / "train.csv")
        held_vids = set(val_df["video_id"].astype(str)) | set(test_df["video_id"].astype(str))

        n_tr_cap = 900 if use_gpu_ort else 550
        n_ev_cap = 100 if use_gpu_ort else 60

        def _is_clean_isign(t: str) -> bool:
            ws = str(t).strip().split()
            return 3 <= len(ws) <= 12 and not any(ch in str(t) for ch in ("#", "@"))

        train_sub = train_df[train_df["text"].astype(str).map(_is_clean_isign) & (~train_df["video_id"].astype(str).isin(held_vids))]
        train_sub = train_sub.sample(n=min(n_tr_cap, len(train_sub)), random_state=42)
        val_sub = val_df[val_df["text"].astype(str).map(_is_clean_isign)].head(n_ev_cap)
        test_sub = test_df[test_df["text"].astype(str).map(_is_clean_isign)].head(n_ev_cap)

        for sp_lbl, sub_df in (("train", train_sub), ("dev_isign", val_sub), ("test_isign", test_sub)):
            for _, r in sub_df.iterrows():
                vp = vid_dir / f"{r['video_id'] if False else r['uid']}.mp4"
                if vp.exists():
                    isign_items.append((f"isign_{r['uid']}", "mp4", str(vp), 3, str(r["text"]).strip(), sp_lbl, "isign"))
    print(f"[iSign] Selected clips: {len(isign_items)}", flush=True)

    all_items = csltr_items + islvt_items + isign_items
    print(f"[Extract] Running rtmlib COCO-133 extraction on {len(all_items)} total clips...", flush=True)
    t_ext0 = time.time()

    pose_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    meta_rows = []
    if use_gpu_ort:
        wb_gpu = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cuda")
        for idx_it, (cid, kind, path_s, stride, txt, sp, src) in enumerate(all_items, 1):
            frames = read_image_folder_frames(path_s) if kind == "imgdir" else read_video_frames(path_s, stride=stride)
            if len(frames) < 4:
                continue
            kps, scs = [], []
            for f in frames:
                kp, sc = wb_gpu(f)
                if kp is None or len(kp) == 0:
                    kps.append(np.zeros((133, 2), dtype=np.float16))
                    scs.append(np.zeros((133,), dtype=np.float16))
                else:
                    kps.append(kp[0].astype(np.float16))
                    scs.append(sc[0].astype(np.float16))
            pose_cache[cid] = (np.stack(kps, axis=0), np.stack(scs, axis=0))
            meta_rows.append((cid, txt, sp, src))
            if idx_it % 250 == 0:
                print(f"  extracted {idx_it}/{len(all_items)} in {time.time() - t_ext0:.0f}s", flush=True)
    else:
        meta_by_cid = {x[0]: (x[4], x[5], x[6]) for x in all_items}
        jobs = [(x[0], x[1], x[2], x[3]) for x in all_items]
        n_workers = min(4, os.cpu_count() or 2)
        spawn_ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=spawn_ctx, initializer=_init_cpu_worker) as ex:
            for idx_it, (cid, kps, scs) in enumerate(ex.map(_extract_item_worker, jobs, chunksize=6), 1):
                if kps is not None:
                    pose_cache[cid] = (kps, scs)
                    txt, sp, src = meta_by_cid[cid]
                    meta_rows.append((cid, txt, sp, src))
                if idx_it % 100 == 0:
                    print(f"  extracted {idx_it}/{len(all_items)} in {time.time() - t_ext0:.0f}s", flush=True)

    print(f"[Extract] Completed {len(pose_cache)} clips in {(time.time() - t_ext0)/60:.1f} min", flush=True)

    train_rows = [r for r in meta_rows if r[2] == "train"]
    dev_csltr = [r for r in meta_rows if r[2] == "dev_csltr"]
    dev_islvt = [r for r in meta_rows if r[2] == "dev_islvt"]
    test_csltr = [r for r in meta_rows if r[2] == "test_csltr"]
    test_islvt = [r for r in meta_rows if r[2] == "test_islvt"]
    test_isign = [r for r in meta_rows if r[2] == "test_isign"]
    print(f"[Splits] train={len(train_rows)}, dev_csltr={len(dev_csltr)}, dev_islvt={len(dev_islvt)}, test_csltr={len(test_csltr)}, test_islvt={len(test_islvt)}, test_isign={len(test_isign)}", flush=True)

    class COCO133ISLDataset(Dataset):
        def __init__(self, rows: List[Tuple[str, str, str, str]], is_train: bool = False):
            self.rows = rows
            self.is_train = is_train

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            cid, txt, _, _ = self.rows[idx]
            kps, scs = pose_cache[cid]
            parts = coco133_to_unisign_parts(kps, scs, max_length=104, is_train=self.is_train)
            return cid, parts, txt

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

    # Domain-balanced weights: 38% CSLTR, 37% ISLVT, 25% iSign
    src_counts = {}
    for _, _, _, src in train_rows:
        src_counts[src] = src_counts.get(src, 0) + 1
    target_mix = {"csltr": 0.38, "islvt": 0.37, "isign": 0.25}
    sample_weights = [target_mix.get(src, 0.2) / max(1, src_counts.get(src, 1)) for (_, _, _, src) in train_rows]
    sampler = WeightedRandomSampler(sample_weights, num_samples=1200, replacement=True)
    train_loader = DataLoader(COCO133ISLDataset(train_rows, is_train=True), batch_size=args.batch_size, sampler=sampler, collate_fn=collate_fn, num_workers=0)

    # Download pretrained OpenASL pose-only checkpoint + build Uni-Sign LoRA
    openasl_ckpt = hf_hub_download("ZechengLi19/Uni-Sign", "openasl_pose_only_slt.pth")
    print(f"[Model] Loaded OpenASL pretrained path: {openasl_ckpt}", flush=True)

    class UniSignCOCO133LoRA(nn.Module):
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

            use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            if use_bf16:
                self.mt5_model.to(dtype=torch.bfloat16)

            for p in self.mt5_model.parameters():
                p.requires_grad = False
            lora_cfg = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.05,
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
            prompt = ["Translate sign language video to English: "] * bs
            tok = self.mt5_tokenizer(prompt, padding="longest", truncation=True, return_tensors="pt").to(embeds.device)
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
            loss_fct = nn.CrossEntropyLoss(label_smoothing=0.10, ignore_index=-100)
            return loss_fct(out["logits"].view(-1, out["logits"].size(-1)).float(), labels.view(-1))

        @torch.no_grad()
        def generate_text(self, src_input: Dict[str, Any], max_new_tokens: int = 48, num_beams: int = 4):
            inputs_embeds, attn = self.encode_pose(src_input)
            seqs = self.mt5_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
            return [t.strip() for t in self.mt5_tokenizer.batch_decode(seqs, skip_special_tokens=True)]

    model = UniSignCOCO133LoRA(openasl_ckpt).to(device)
    pose_params, lora_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (lora_params if "lora_" in n else pose_params).append(p)
    optimizer = torch.optim.AdamW([{"params": pose_params, "lr": args.lr_pose}, {"params": lora_params, "lr": args.lr_lora}], weight_decay=0.01)

    steps_per_ep = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = args.epochs * steps_per_ep
    warmup = max(10, int(0.06 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: (s / warmup) if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))),
    )

    @torch.no_grad()
    def eval_rows(rows: List[Tuple[str, str, str, str]], name: str, num_beams: int = 4):
        if not rows:
            return {"count": 0, "bleu_1": 0.0, "bleu_4": 0.0, "rouge_l": 0.0, "chrf": 0.0}, []
        model.eval()
        dl = DataLoader(COCO133ISLDataset(rows, is_train=False), batch_size=6, shuffle=False, collate_fn=collate_fn)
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
        exact = float(np.mean([h.strip().lower().rstrip(".!?") == r.strip().lower().rstrip(".!?") for h, r in zip(hyps, refs)])) * 100.0
        m = {
            "split": name,
            "count": len(refs),
            "bleu_1": round(bleu.precisions[0], 2),
            "bleu_4": round(bleu.score, 2),
            "rouge_l": round(rouge_l, 2),
            "chrf": round(chrf, 2),
            "exact_match": round(exact, 2),
        }
        ex = [{"clip_id": c, "ref": r, "hyp": h} for c, r, h in zip(cids, refs, hyps)]
        return m, ex

    ckpt_out = work_dir / "unisign_coco133_isl_best.pt"
    best_score = -1.0
    history = []

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step, (src, tgt) in enumerate(train_loader, 1):
            for k in ("body", "left", "right", "face_all", "attention_mask"):
                src[k] = src[k].to(device)
            loss = model(src, tgt) / args.grad_accum
            loss.backward()
            run_loss += float(loss.item()) * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = run_loss / max(1, len(train_loader))
        if ep % 4 == 0 or ep == args.epochs:
            m_c, _ = eval_rows(dev_csltr, "dev_csltr", num_beams=1)
            m_v, _ = eval_rows(dev_islvt, "dev_islvt", num_beams=1)
            comb = 0.5 * (0.5 * m_c["bleu_4"] + 0.5 * m_c["rouge_l"]) + 0.5 * (0.5 * m_v["bleu_4"] + 0.5 * m_v["rouge_l"])
            print(
                f"[Ep {ep:02d}/{args.epochs}] loss={avg_loss:.4f} | "
                f"dev_csltr B4={m_c['bleu_4']} RL={m_c['rouge_l']} EM={m_c['exact_match']}% | "
                f"dev_islvt B4={m_v['bleu_4']} RL={m_v['rouge_l']} EM={m_v['exact_match']}% | "
                f"comb={comb:.2f} ({time.time() - t0:.1f}s)",
                flush=True,
            )
            history.append({"epoch": ep, "loss": round(avg_loss, 4), "dev_csltr": m_c, "dev_islvt": m_v})
            if comb > best_score:
                best_score = comb
                pose_prefixes = ("proj_linear.", "gcn_modules.", "fusion_gcn_modules.", "part_para", "pose_proj.")
                sd = model.state_dict()
                torch.save(
                    {
                        "pose_state": {k: v.detach().cpu() for k, v in sd.items() if k.startswith(pose_prefixes)},
                        "lora_state": {k: v.detach().cpu() for k, v in sd.items() if "lora_" in k},
                        "meta": {
                            "epoch": ep,
                            "pose_format": "coco133",
                            "init": "openasl_pose_only_slt",
                            "lora_r": args.lora_r,
                            "lora_alpha": args.lora_alpha,
                            "modules_to_save": None,
                            "dev_csltr": m_c,
                            "dev_islvt": m_v,
                        },
                    },
                    ckpt_out,
                )
                print(f"  -> Saved {ckpt_out.name} ({ckpt_out.stat().st_size / 1e6:.1f} MB)", flush=True)
        else:
            print(f"[Ep {ep:02d}/{args.epochs}] loss={avg_loss:.4f} ({time.time() - t0:.1f}s)", flush=True)

    # Final beam=4 evaluation across all held-out test splits
    ck = torch.load(ckpt_out, map_location="cpu", weights_only=False)
    model.load_state_dict({**ck["pose_state"], **ck["lora_state"]}, strict=False)
    splits_out = {}
    for sp_name, rows in (("test_csltr", test_csltr), ("test_islvt", test_islvt), ("test_isign", test_isign), ("dev_csltr", dev_csltr), ("dev_islvt", dev_islvt)):
        m, ex = eval_rows(rows, sp_name, num_beams=4)
        splits_out[sp_name] = {"metrics": m, "examples": ex[:25]}
        print(f"[FINAL {sp_name}] n={m['count']} BLEU-1={m['bleu_1']} BLEU-4={m['bleu_4']} ROUGE-L={m['rouge_l']} chrF={m['chrf']} Exact={m['exact_match']}%", flush=True)
        for e in ex[:6]:
            print(f"   REF: {e['ref']}  ||  HYP: {e['hyp']}", flush=True)

    rep = {"history": history, "splits": splits_out}
    (work_dir / "unisign_coco133_isl_eval.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("[DONE] Evaluation report saved!", flush=True)


if __name__ == "__main__":
    main()

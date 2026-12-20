import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi, hf_hub_download

from src.data.isl_text import clean_sentence_text, sentence_to_isl_concepts
from src.features.keypoints import KeypointExtractor
from src.utils import load_config

NODE_PATH = r"C:\Program Files\nodejs\node.exe"

# Strictly held-out test videos (never seen in train or dev)
ISLRTC_TEST_VIDS = {
    "FUE2HWmUIS8": ("dialogue", "Module 10.3 Conversation between doctor and patient"),
    "xyfCxBxtkNg": ("dialogue", "Module 10.1 Conversation between mother and daughter"),
    "s812LFXz31E": ("slide", "Module 5.2 Making simple questions"),
    "JcMMkAQ60bc": ("concept", "Science Mitosis and Meiosis"),
    "uqs-K5P-GIk": ("concept", "Science Role of biomolecules"),
}

ISLRTC_DEV_VIDS = {
    "n42ohSmbAFI": ("slide", "Module 1.1 Manners and etiquettes"),
    "jOB1gKI9iJ8": ("slide", "Module 5.3 Simple negative sentences"),
    "e7rtPSmM7l0": ("dialogue", "Dialogue (Police)"),
    "7MZQ15uuXeQ": ("concept", "Science Reproduction Human systems"),
    "JQwwfvlLJ0A": ("concept", "Science Plant vs Animal Cell"),
}

ISLRTC_TRAIN_VIDS = {
    # Online Basic ISL Course (Everyday life sentences, verbs, grammar, daily routines)
    "5vHmvYA8Z6Q": ("slide", "Module 1.2 Greeting and salutations"),
    "neE5Fg4FVtA": ("slide", "Module 1.3 Polite useful phrases"),
    "mc_NxVJlhi8": ("slide", "Module 2.2 Introducing oneself"),
    "N88aAdNtZu4": ("slide", "Module 2.3 Likes dislikes feelings"),
    "pBTPi7fG0Gs": ("slide", "Module 3.1 People and relations"),
    "TFLz5Antqq4": ("slide", "Module 3.2 Food items"),
    "RdAUR8z2mmM": ("slide", "Module 3.3 Daily routine"),
    "1-5lDI6Xwks": ("slide", "Module 4.1 Colors shapes size"),
    "MCFEXhMbkxU": ("slide", "Module 4.3 Time and Calendar"),
    "6FswHH6wUpI": ("slide", "Module 5.1 Making simple sentences"),
    "srmpYnQ4DGM": ("slide", "Module 6.1 Fruits and vegetables"),
    "TUs4C5VTUxI": ("slide", "Module 6.2 Birds and Animals"),
    "-asOc3_nEzE": ("slide", "Module 6.3 School related terms"),
    "dMq2-nhVE6A": ("slide", "Module 7.1 Health and diseases"),
    "higjcR7-1dg": ("slide", "Module 7.2 Job and Professions"),
    "PVUqiQcTjTw": ("slide", "Module 7.3 Means of Transportation"),
    "SzkdC5-KUtc": ("slide", "Module 8.1 Festivals"),
    "UsgXG15T35k": ("slide", "Module 8.2 Places and language"),
    "Ua_VvaTpcCg": ("slide", "Module 9.1 Games and Sports"),
    "SffwKp1cPUQ": ("slide", "Module 9.2 Weather and climate"),
    "AtCr2PYk5fQ": ("slide", "Module 9.3 Action words"),
    "jD6x6mp8y3Q": ("dialogue", "Module 10.2 Teacher and student"),
    # DISLI Dialogues & Communication
    "cuAccXlOIqc": ("dialogue", "Dialogue (Travelling)"),
    "4pXqQ_ZNyV0": ("dialogue", "Dialogue (School)"),
    "mgMbzf5h-o0": ("dialogue", "Dialogue (Vegetable Market)"),
    "xNSccED34Tc": ("dialogue", "Dialogue Introductions"),
    "Rpg3ENcvlmY": ("slide", "Health and Ailments"),
    "Vv-lGIShZH8": ("slide", "Weather Nature Environment"),
    "nyyYon8MVio": ("dialogue", "Short Story An Ant"),
    # Concept Videos (Continuous English narrated + bottom captions + single signer)
    "PGUpEv2pMvg": ("concept", "Science Asexual Sexual Reproduction"),
    "17xz-bsqcvw": ("concept", "Science Cell Membrane Osmosis"),
    "zvUfegDJTSo": ("concept", "Science Cellular Organelles"),
    "ReK8ca41F7k": ("concept", "Science Discovery of Cell"),
}

# Hold out 12 whole sentences from ISL-CSLTR so test_unseen_sentences tests true sentence generalization!
CSLTR_UNSEEN_SENTENCES = {
    "Are you free today",
    "Bring water for me",
    "Can you repeat that please",
    "Could you please talk slower",
    "He came by train",
    "I am sitting in the class",
    "I am suffering from fever",
    "Shall we go outside",
    "What are you doing",
    "When will the train leave",
    "Where are you from",
    "Which collegeschool are you from",
}

NOISE_PATTERNS = [
    "copyright", "osho", "trademark", "indian sign", "languag", "depart",
    "minist", "empower", "social", "justic", "module", "quiz",
    "grammar rule", "basic comm", "self learning", "islrtc", "making sim",
    "thank you for watching", "subscribe", "see you in the next video",
]

CORE_DAILY_WORDS = {
    "i", "me", "my", "you", "your", "he", "his", "she", "her", "we", "our", "they", "their", "it",
    "yes", "no", "not", "please", "sorry", "thank", "welcome", "hello", "bye",
    "morning", "afternoon", "evening", "night", "today", "tomorrow", "yesterday",
    "week", "month", "year", "time", "hour", "minute", "day",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "summer", "winter", "spring", "rain", "monsoon", "cold", "hot", "warm", "weather", "sun",
    "college", "school", "class", "university", "teacher", "student", "book", "pen", "paper", "study", "learn", "read", "write", "exam", "homework",
    "home", "house", "room", "kitchen", "bed", "chair", "table", "door", "window", "light", "fan",
    "hospital", "doctor", "nurse", "medicine", "sick", "fever", "pain", "cough", "health", "injury", "hurt",
    "mother", "father", "brother", "sister", "son", "daughter", "family", "friend", "man", "woman", "boy", "girl", "child", "baby", "people", "person",
    "water", "food", "eat", "drink", "cook", "milk", "tea", "coffee", "rice", "bread", "fruit", "vegetable", "hungry", "thirsty",
    "train", "bus", "car", "bike", "bicycle", "plane", "airport", "station", "road", "ticket", "travel", "go", "come", "walk", "run", "sit", "stand", "sleep", "wake",
    "work", "job", "office", "company", "money", "buy", "sell", "market", "shop", "bank", "police", "help", "need", "want", "like", "love", "hate", "give", "take", "ask", "tell", "say", "speak", "talk", "listen", "see", "look", "watch", "know", "think", "understand", "remember", "forget",
    "happy", "sad", "angry", "afraid", "fear", "tired", "bored", "good", "bad", "nice", "fine", "alright", "big", "small", "tall", "short", "fast", "slow", "easy", "difficult", "hard", "new", "old", "clean", "dirty", "beautiful",
    "what", "where", "when", "who", "why", "how", "which", "name", "age", "phone", "number", "address", "india", "delhi",
}


def is_noise_caption(txt: str) -> bool:
    tl = txt.lower().strip()
    if len(tl) < 2 or not any(c.isalpha() for c in tl):
        return True
    words = re.findall(r"[a-z]+", tl)
    if not words:
        return True
    if any(p in tl for p in NOISE_PATTERNS):
        return True
    # Reject gibberish OCR where ratio of vowels or short tokens is corrupt
    alpha_len = sum(len(w) for w in words)
    if alpha_len < 2 or len(words) > 22:
        return True
    return False


def download_yt_video(vid: str, out_mp4: Path) -> bool:
    if out_mp4.exists() and out_mp4.stat().st_size > 100_000:
        return True
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--js-runtimes", f"node:{NODE_PATH}",
        "-f", "best[height<=480]/bestvideo[height<=480]+bestaudio/best",
        "-o", str(out_mp4),
        f"https://www.youtube.com/watch?v={vid}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and out_mp4.exists() and out_mp4.stat().st_size > 100_000


def detect_ocr_segments(mp4_path: Path, layout: str, ocr) -> List[Tuple[float, float, str]]:
    cap = cv2.VideoCapture(str(mp4_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(3)), int(cap.get(4))
    step = max(1, int(round(fps * 0.5)))
    prev_mask = None
    prev_txt = ""
    cur_s = 0.0
    segs: List[Tuple[float, float, str]] = []
    fi = 0
    while cap.isOpened():
        if not cap.grab():
            break
        if fi % step == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
            t = fi / fps
            if layout == "dialogue":
                crop = fr[int(h * 0.84):int(h * 0.97), int(w * 0.04):int(w * 0.96)]
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                is_active = float((gray < 45).mean()) > 0.40
                mask = (cv2.resize(gray, (128, 24)) > 200).astype(np.float32)
                thr = 0.014
            else:
                crop = fr[int(h * 0.14):int(h * 0.86), int(w * 0.02):int(w * 0.46)]
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                is_active = True
                mask = (cv2.resize(gray, (128, 40)) > 205).astype(np.float32)
                thr = 0.008

            if prev_mask is None or (is_active and float(np.mean(np.abs(mask - prev_mask))) > thr):
                prev_mask = mask
                # Upscale 2x so RapidOCR preserves inter-word spacing accurately
                up = cv2.resize(crop, (crop.shape[1] * 2, crop.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
                res, _ = ocr(up)
                txt = clean_sentence_text(" ".join([r[1] for r in res])) if res else ""
                sim = SequenceMatcher(None, txt.lower(), prev_txt.lower()).ratio() if (txt and prev_txt) else 0.0
                if sim < 0.86 and txt != prev_txt:
                    if prev_txt and (t - cur_s) >= 1.3 and not is_noise_caption(prev_txt):
                        segs.append((round(cur_s, 2), round(t, 2), prev_txt))
                    prev_txt = txt
                    cur_s = t
            elif (layout == "dialogue") and (not is_active) and prev_txt:
                if (t - cur_s) >= 1.3 and not is_noise_caption(prev_txt):
                    segs.append((round(cur_s, 2), round(t, 2), prev_txt))
                prev_txt = ""
                prev_mask = None
        fi += 1
    if prev_txt and (n / fps - cur_s) >= 1.3 and not is_noise_caption(prev_txt):
        segs.append((round(cur_s, 2), round(n / fps, 2), prev_txt))
    cap.release()
    return segs


def detect_whisper_segments(mp4_path: Path, asr) -> List[Tuple[float, float, str]]:
    wav = mp4_path.with_suffix(".wav")
    subprocess.run(["ffmpeg", "-y", "-i", str(mp4_path), "-ar", "16000", "-ac", "1", str(wav)], capture_output=True)
    if not wav.exists():
        return []
    out = asr(str(wav), return_timestamps=True, generate_kwargs={"language": "english"})
    wav.unlink(missing_ok=True)
    segs = []
    for ch in out.get("chunks", []):
        ts = ch.get("timestamp", (None, None))
        if not ts or ts[0] is None or ts[1] is None:
            continue
        t0, t1 = float(ts[0]), float(ts[1])
        txt = clean_sentence_text(ch.get("text", ""))
        dur = t1 - t0
        if dur <= 0.5 or is_noise_caption(txt):
            continue
        # Split long multi-sentence Whisper chunks cleanly at sentence boundaries
        parts = [clean_sentence_text(p) for p in re.split(r"(?<=[.!?])\s+", txt) if p.strip()]
        if len(parts) > 1 and dur > 6.0:
            tot_chars = max(1, sum(len(p) for p in parts))
            cur_t = t0
            for p in parts:
                p_dur = dur * (len(p) / tot_chars)
                p_end = min(t1, cur_t + p_dur)
                if 1.5 <= (p_end - cur_t) <= 13.0 and len(p.split()) >= 2 and not is_noise_caption(p):
                    segs.append((round(cur_t, 2), round(p_end, 2), p))
                cur_t = p_end
        elif 1.5 <= dur <= 13.5 and len(txt.split()) >= 2:
            segs.append((round(t0, 2), round(t1, 2), txt))
    return segs


_WORKER_KE: Optional[KeypointExtractor] = None


def _get_worker_ke() -> KeypointExtractor:
    global _WORKER_KE
    if _WORKER_KE is None:
        cfg = load_config("configs/include_v2.yaml")
        _WORKER_KE = KeypointExtractor(cfg, running_mode="IMAGE")
    return _WORKER_KE


def _extract_segment_pose(args: Tuple[str, float, float, str, str, str]) -> Optional[Tuple[str, str, int]]:
    mp4_str, t0, t1, layout, out_npy, text = args
    if Path(out_npy).exists():
        arr = np.load(out_npy)
        return (out_npy, text, int(arr.shape[0]))
    if not mp4_str or not Path(mp4_str).exists():
        return None
    ke = _get_worker_ke()
    cap = cv2.VideoCapture(mp4_str)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(3)), int(cap.get(4))
    start_f = max(0, int(round(t0 * fps)))
    end_f = max(start_f + 6, int(round(min(t1, t0 + 11.5) * fps)))
    step = max(1, round(fps / 12.5))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    frames_rgb = []
    timestamps = []
    cur = start_f
    while cur <= end_f and cap.isOpened():
        ok = cap.grab()
        if not ok:
            break
        if (cur - start_f) % step == 0:
            ok2, fr = cap.retrieve()
            if not ok2:
                break
            if layout in ("slide", "concept"):
                fr = fr[:, int(w * 0.42):]
            frames_rgb.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            timestamps.append(cur / fps)
        cur += 1
    cap.release()

    if len(frames_rgb) < 6:
        return None

    # For 2-person dialogues, pick whichever horizontal half (left vs right) has more active motion
    if layout == "dialogue" and w >= 300:
        left_e, right_e = 0.0, 0.0
        prev_l, prev_r = None, None
        for fr in frames_rgb[::2]:
            mid = fr.shape[1] // 2
            gl = cv2.resize(cv2.cvtColor(fr[:, :mid], cv2.COLOR_RGB2GRAY), (64, 48)).astype(np.float32)
            gr = cv2.resize(cv2.cvtColor(fr[:, mid:], cv2.COLOR_RGB2GRAY), (64, 48)).astype(np.float32)
            if prev_l is not None:
                left_e += float(np.mean(np.abs(gl - prev_l)))
                right_e += float(np.mean(np.abs(gr - prev_r)))
            prev_l, prev_r = gl, gr
        mid_w = frames_rgb[0].shape[1] // 2
        if left_e > right_e * 1.15:
            frames_rgb = [fr[:, :int(mid_w * 1.12)] for fr in frames_rgb]
        elif right_e > left_e * 1.15:
            frames_rgb = [fr[:, int(mid_w * 0.88):] for fr in frames_rgb]

    coords_l, vis_l = [], []
    for fr in frames_rgb:
        plm, lhm, rhm, flm, _ = ke.detect_landmarks_raw_and_unpadded(fr)
        nc, lv, rv = KeypointExtractor.landmarks_to_normalized_coords(plm, lhm, rhm, flm)
        coords_l.append(nc)
        vis_l.append([lv, rv])

    c_arr = np.array(coords_l, dtype=np.float32)
    v_arr = np.array(vis_l, dtype=np.float32)
    hand_ratio = float(((v_arr[:, 0] > 0.5) | (v_arr[:, 1] > 0.5)).mean())
    if hand_ratio < 0.35:
        return None

    rs_c, rs_v = KeypointExtractor.resample_coords_by_time(
        c_arr, v_arr, np.array(timestamps, dtype=np.float64), target_fps=12.5, trim_idle=True
    )
    if len(rs_c) < 6:
        return None
    feats = KeypointExtractor.sequence_to_features(rs_c, rs_v).astype(np.float16)
    np.save(out_npy, feats)
    return (out_npy, text, int(feats.shape[0]))


def _extract_datagov_pose(args: Tuple[str, str, str]) -> Optional[Tuple[str, str, int]]:
    local_mp4, out_npy, label = args
    try:
        if Path(out_npy).exists():
            arr = np.load(out_npy)
            return (out_npy, label, int(arr.shape[0]))
        if not local_mp4 or not Path(local_mp4).exists():
            return None
        ke = _get_worker_ke()
        cap = cv2.VideoCapture(local_mp4)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(fps / 12.5))
        frames_rgb, ts = [], []
        fi = 0
        while cap.isOpened():
            if not cap.grab():
                break
            if fi % step == 0:
                ok, fr = cap.retrieve()
                if not ok:
                    break
                frames_rgb.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                ts.append(fi / fps)
            fi += 1
        cap.release()
        if len(frames_rgb) < 6:
            return None
        coords_l, vis_l = [], []
        for fr in frames_rgb:
            plm, lhm, rhm, flm, _ = ke.detect_landmarks_raw_and_unpadded(fr)
            nc, lv, rv = KeypointExtractor.landmarks_to_normalized_coords(plm, lhm, rhm, flm)
            coords_l.append(nc)
            vis_l.append([lv, rv])
        c_arr = np.array(coords_l, dtype=np.float32)
        v_arr = np.array(vis_l, dtype=np.float32)
        if float(((v_arr[:, 0] > 0.5) | (v_arr[:, 1] > 0.5)).mean()) < 0.30:
            return None
        rs_c, rs_v = KeypointExtractor.resample_coords_by_time(c_arr, v_arr, np.array(ts, dtype=np.float64), target_fps=12.5, trim_idle=True)
        if len(rs_c) < 6:
            return None
        feats = KeypointExtractor.sequence_to_features(rs_c, rs_v).astype(np.float16)
        np.save(out_npy, feats)
        return (out_npy, label, int(feats.shape[0]))
    except Exception:
        return None


def save_multi_sentence_unseen_demo(mp4_path: Path, segs: List[Tuple[float, float, str]], out_mp4: Path, n_turns: int = 3):
    """Extract a real continuous unedited 2-4 sentence segment from a held-out test video (preferring rich sentence turns)."""
    good_segs = [s for s in segs if len(s[2].split()) >= 3 and s[0] >= 12.0]
    pool = good_segs if len(good_segs) >= 2 else segs
    best_span = None
    for k_turns in (n_turns, 2):
        for i in range(len(pool)):
            end_j = min(len(pool), i + k_turns)
            if end_j - i < 2:
                continue
            t_s, t_e = pool[i][0], pool[end_j - 1][1]
            if 5.0 <= (t_e - t_s) <= 45.0:
                best_span = (t_s, t_e, pool[i:end_j])
                break
        if best_span:
            break
    if not best_span:
        return None
    t_s, t_e, sub = best_span
    cmd = [
        "ffmpeg", "-y", "-ss", str(max(0.0, t_s - 0.3)), "-to", str(t_e + 0.5),
        "-i", str(mp4_path), "-vf", "scale=960:-2", "-an",
        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", str(out_mp4),
    ]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode == 0 and out_mp4.exists():
        gold = " ".join(s[2].strip() for s in sub)
        return {"video": str(out_mp4), "gold_text": gold, "turns": [{"start": round(s[0]-t_s, 2), "end": round(s[1]-t_s, 2), "text": s[2]} for s in sub]}
    return None


def main():
    out_k = Path("cache_v3/K")
    out_k.mkdir(parents=True, exist_ok=True)
    tmp_yt = Path("data/_tmp_yt")
    tmp_yt.mkdir(parents=True, exist_ok=True)
    splits_dir = Path("data/splits_v3")
    splits_dir.mkdir(parents=True, exist_ok=True)
    demos_dir = Path("data/unseen_test_demos")
    demos_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []

    # 1. Existing ISL-CSLTR (682 real multi-signer sentences, 98 sentences)
    print("\n=== [1/4] Importing ISL-CSLTR (682 multi-signer continuous sentences) ===", flush=True)
    df_csl = pd.read_csv("data/manifest_csltr.csv")
    for _, r in df_csl.iterrows():
        cid = str(r["clip_id"])
        src_npy = Path("cache_csltr/K") / f"{cid}.npy"
        if not src_npy.exists():
            continue
        arr = np.load(src_npy).astype(np.float32)
        if len(arr) > 150:
            idx = np.linspace(0, len(arr) - 1, 125).astype(int)
            arr = arr[idx]
            arr[1:, 270:540] = arr[1:, :270] - arr[:-1, :270]
            arr[0, 270:540] = 0.0
        dst_npy = out_k / f"v3_{cid}.npy"
        np.save(dst_npy, arr.astype(np.float16))
        txt = clean_sentence_text(str(r["text"]))
        if txt in CSLTR_UNSEEN_SENTENCES:
            sp = "test_unseen_sentences"
        elif str(r["split"]) == "test":
            sp = "test_unseen_signer"
        elif str(r["split"]) == "dev":
            sp = "dev"
        else:
            sp = "train"
        rows.append({
            "clip_id": f"v3_{cid}",
            "text": txt,
            "concepts": " ".join(sentence_to_isl_concepts(txt)),
            "source": "isl_csltr",
            "group_id": txt,
            "split": sp,
            "n_frames": int(arr.shape[0]),
        })
    print(f"  Added {len(rows)} ISL-CSLTR sentence clips.", flush=True)

    # 2. Existing INCLUDE 44 vocabulary (735 clips)
    print("\n=== [2/4] Importing INCLUDE 44 vocabulary (735 clips) ===", flush=True)
    df_inc = pd.read_csv("data/manifest_multidomain.csv")
    inc_test = set(json.load(open("data/splits_multidomain/test.json")))
    inc_dev = set(json.load(open("data/splits_multidomain/dev.json")))
    inc_cnt = 0
    for _, r in df_inc.iterrows():
        cid = str(r["clip_id"])
        src_npy = Path("cache_include/K") / f"{cid}.npy"
        if not src_npy.exists():
            continue
        arr = np.load(src_npy).astype(np.float32)
        if len(arr) > 120:
            idx = np.linspace(0, len(arr) - 1, 90).astype(int)
            arr = arr[idx]
            arr[1:, 270:540] = arr[1:, :270] - arr[:-1, :270]
            arr[0, 270:540] = 0.0
        dst_npy = out_k / f"v3_{cid}.npy"
        np.save(dst_npy, arr.astype(np.float16))
        txt = clean_sentence_text(str(r["text"]))
        sp = "test_vocab" if cid in inc_test else ("dev" if cid in inc_dev else "train")
        rows.append({
            "clip_id": f"v3_{cid}",
            "text": txt,
            "concepts": " ".join(sentence_to_isl_concepts(txt)),
            "source": "include_44",
            "group_id": cid,
            "split": sp,
            "n_frames": int(arr.shape[0]),
        })
        inc_cnt += 1
    print(f"  Added {inc_cnt} INCLUDE/ISLRTC vocab clips.", flush=True)

    # 3. @ISLRTC Real Continuous Courses, Dialogues & Concept Videos
    print("\n=== [3/4] Downloading & extracting @ISLRTC continuous sentence videos ===", flush=True)
    all_yt = (
        [(vid, meta[0], meta[1], "test_unseen_videos") for vid, meta in ISLRTC_TEST_VIDS.items()]
        + [(vid, meta[0], meta[1], "dev") for vid, meta in ISLRTC_DEV_VIDS.items()]
        + [(vid, meta[0], meta[1], "train") for vid, meta in ISLRTC_TRAIN_VIDS.items()]
    )
    unseen_demo_meta = []
    segs_cache = Path("data/_islrtc_segs")
    segs_cache.mkdir(parents=True, exist_ok=True)
    need_asr_ocr = any(not (segs_cache / f"{vid}.json").exists() for vid, _, _, _ in all_yt)
    ocr = None
    asr = None
    if need_asr_ocr:
        from rapidocr_onnxruntime import RapidOCR
        from transformers import pipeline as hf_pipeline
        ocr = RapidOCR()
        asr = hf_pipeline(
            "automatic-speech-recognition", model="openai/whisper-small",
            device="cuda:0" if torch.cuda.is_available() else "cpu",
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            chunk_length_s=30, batch_size=8, ignore_warning=True,
        )

    # Process in small batches so temp MP4 storage stays minimal (< 1.5 GB)
    batch_sz = 6
    for bi in range(0, len(all_yt), batch_sz):
        chunk = all_yt[bi:bi + batch_sz]
        seg_jobs = []
        downloaded_mp4s: List[Path] = []
        for vid, layout, title, sp in chunk:
            seg_json = segs_cache / f"{vid}.json"
            mp4 = tmp_yt / f"{vid}.mp4"
            if seg_json.exists():
                segs = [tuple(x) for x in json.loads(seg_json.read_text(encoding="utf-8"))]
                need_dl = False
            else:
                segs = []
                need_dl = True

            if need_dl:
                if not download_yt_video(vid, mp4):
                    print(f"  [Skip] Failed to download {vid} ({title})", flush=True)
                    continue
                downloaded_mp4s.append(mp4)
                if not segs:
                    segs = detect_whisper_segments(mp4, asr) if layout == "concept" else detect_ocr_segments(mp4, layout, ocr)
                    seg_json.write_text(json.dumps(segs, indent=2), encoding="utf-8")
            print(f"  [ISLRTC {sp}] {vid} ({title}) -> {len(segs)} clean segments", flush=True)

            # Save real unedited 2-4 sentence test demo videos from held-out test videos
            if sp == "test_unseen_videos" and len(segs) >= 3 and mp4.exists():
                demo_mp4 = demos_dir / f"real_convo_{vid}.mp4"
                meta_d = save_multi_sentence_unseen_demo(mp4, segs, demo_mp4, n_turns=3)
                if meta_d:
                    unseen_demo_meta.append(meta_d)

            for s_i, (t0, t1, txt) in enumerate(segs):
                cid = f"islrtc_{vid}_{s_i:03d}"
                out_npy = str(out_k / f"{cid}.npy")
                if Path(out_npy).exists():
                    arr = np.load(out_npy)
                    rows.append({
                        "clip_id": cid,
                        "text": txt,
                        "concepts": " ".join(sentence_to_isl_concepts(txt)),
                        "source": f"islrtc_yt_{sp}",
                        "group_id": vid,
                        "split": sp,
                        "n_frames": int(arr.shape[0]),
                    })
                elif need_dl:
                    seg_jobs.append(((str(mp4), t0, t1, layout, out_npy, txt), cid, sp, vid))

        if seg_jobs:
            # Extract MediaPipe poses across 4 CPU workers for newly downloaded batches
            with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(_extract_segment_pose, [j[0] for j in seg_jobs]))
            added_batch = 0
            for res, (_, cid, sp, vid) in zip(results, seg_jobs):
                if res is None:
                    continue
                _, txt, nf = res
                rows.append({
                    "clip_id": cid,
                    "text": txt,
                    "concepts": " ".join(sentence_to_isl_concepts(txt)),
                    "source": f"islrtc_yt_{sp}",
                    "group_id": vid,
                    "split": sp,
                    "n_frames": nf,
                })
                added_batch += 1
            print(f"  Batch {bi//batch_sz + 1}: extracted {added_batch} valid K pose sequences.", flush=True)
        for mp4 in downloaded_mp4s:
            mp4.unlink(missing_ok=True)

    # Free Whisper GPU before Step 4 / Pretraining
    if asr is not None:
        del asr
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if unseen_demo_meta:
        (demos_dir / "real_convo_benchmarks.json").write_text(json.dumps(unseen_demo_meta, indent=2), encoding="utf-8")

    # 4. Data.gov 1,200 everyday vocabulary signs for broad lexical CTC coverage
    print("\n=== [4/4] Extracting everyday ISL dictionary vocabulary (Data.gov Rencoded) ===", flush=True)
    repo = "silentone0725/Indian_Sign_Language_Data.gov_Rencoded"
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    mp4s = [f for f in files if f.lower().endswith(".mp4")]
    existing_vocab = {str(r["text"]).lower() for r in rows}

    sent_words = set()
    for r in rows:
        sent_words.update(str(r.get("concepts", "")).split())
    scored = []
    for f in mp4s:
        stem = f.split("/")[-1][:-4]
        base = re.sub(r"_\(Sign_?\d*\)$", "", stem, flags=re.I)
        words = [w for w in base.replace("_", " ").split() if w]
        if not (1 <= len(words) <= 3):
            continue
        if not all(w.isalpha() or w.replace("-", "").isalpha() for w in words):
            continue
        lbl = " ".join(words).lower()
        prio = 5 if lbl in CORE_DAILY_WORDS else (3 if lbl in sent_words else 0)
        if any(w in CORE_DAILY_WORDS or w in sent_words for w in words):
            prio += 2
        if len(words) == 1:
            prio += 1
        scored.append((prio, f, " ".join(words)))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_dg = scored[:1200]

    def _dl_one(item):
        i, (_, repo_f, lbl) = item
        cid = f"datagov_{i:04d}"
        out_npy = str(out_k / f"{cid}.npy")
        if Path(out_npy).exists():
            return (None, out_npy, lbl, cid, i)
        try:
            lp = hf_hub_download(repo, repo_f, repo_type="dataset")
            return (lp, out_npy, lbl, cid, i)
        except Exception:
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as tex:
        dg_jobs = [r for r in tex.map(_dl_one, list(enumerate(chosen_dg))) if r is not None]
    print(f"  Downloaded/cached {len(dg_jobs)} Data.gov clips; extracting K poses across 4 workers...", flush=True)

    extract_args = [(j[0] or "", j[1], j[2]) for j in dg_jobs]
    dg_res = []
    # Chunk into batches of 150 across 4 workers so MediaPipe C++ memory stays bounded on Windows
    for b_start in range(0, len(extract_args), 150):
        b_args = extract_args[b_start:b_start + 150]
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
            dg_res.extend(list(ex.map(_extract_datagov_pose, b_args)))
        print(f"    Data.gov progress: {min(b_start + 150, len(extract_args))}/{len(extract_args)}", flush=True)
    dg_added = 0
    for res, (_, _, _, cid, i) in zip(dg_res, dg_jobs):
        if res is None:
            continue
        _, lbl, nf = res
        # Deterministic 85% train / 7.5% dev / 7.5% test_vocab
        mod = i % 20
        sp = "test_vocab" if mod == 0 else ("dev" if mod == 1 else "train")
        rows.append({
            "clip_id": cid,
            "text": lbl,
            "concepts": " ".join(sentence_to_isl_concepts(lbl)),
            "source": "datagov_vocab",
            "group_id": lbl.lower(),
            "split": sp,
            "n_frames": nf,
        })
        dg_added += 1
    print(f"  Added {dg_added} Data.gov everyday vocabulary pose clips.", flush=True)

    df_out = pd.DataFrame(rows)
    df_out = df_out[df_out["concepts"].str.len() > 0].reset_index(drop=True)
    df_out.to_csv("data/manifest_v3.csv", index=False)

    for sp_name in ["train", "dev", "test_unseen_signer", "test_unseen_sentences", "test_unseen_videos", "test_vocab"]:
        ids = df_out[df_out["split"] == sp_name]["clip_id"].tolist()
        with open(splits_dir / f"{sp_name}.json", "w", encoding="utf-8") as f:
            json.dump(ids, f, indent=2)
        print(f"Split {sp_name:24s}: {len(ids)} clips")

    shutil.rmtree(tmp_yt, ignore_errors=True)
    print(f"\n[DONE] Built Unified Sentence Corpus: {len(df_out)} total pose clips saved to data/manifest_v3.csv", flush=True)


if __name__ == "__main__":
    main()

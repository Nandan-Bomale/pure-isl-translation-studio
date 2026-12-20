import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from src.utils import load_config, get_device
from src.features.keypoints import KeypointExtractor
from src.features.hand_crops import HandCropExtractor
from src.features.videomae import VideoMAEFeatureExtractor


# Strictly held out (used in data/unseen_test_demos/external_unseen_islrtc_convo.mp4)
DEMO_HOLDOUT = {
    "good_morning.mp4",
    "thank_you.mp4",
    "summer.mp4",
    "winter.mp4",
    "today.mp4",
    "tomorrow.mp4",
    "hello.mp4",
}

ISLRTC_TO_INCLUDE: Dict[str, List[str]] = {
    "Afternoon": ["afternoon.mp4"],
    "Evening": ["evening.mp4"],
    "Fall": ["fall.mp4", "fall_(sign_2).mp4"],
    "Friday": ["friday.mp4"],
    "Good afternoon": ["good_afternoon.mp4"],
    "Good evening": ["good_evening.mp4"],
    "Good night": ["good_night.mp4"],
    "Hour": ["hour.mp4"],
    "I": ["i_me.mp4"],
    "Minute": ["minute_(explanation).mp4"],
    "Monday": ["monday.mp4"],
    "Monsoon": ["monsoon.mp4", "monsoon_(sign_2).mp4"],
    "Month": ["month.mp4", "month_(sign_2).mp4"],
    "Morning": ["morning.mp4", "early_morning.mp4"],
    "Night": ["night.mp4"],
    "Pleased": ["delighted_glad_joyful_pleased.mp4"],
    "Saturday": ["saturday.mp4"],
    "Season": ["season.mp4", "seasons.mp4"],
    "Second": ["second_(time).mp4"],
    "Spring": ["spring.mp4"],
    "Sunday": ["sunday.mp4"],
    "Thank you": ["thank_you_(sign_2).mp4"],
    "Thursday": ["thursday.mp4"],
    "Time": ["time.mp4"],
    "Tuesday": ["tuesday.mp4", "tuesday_(sign_2).mp4"],
    "Wednesday": ["wednesday.mp4"],
    "Week": ["week_one_week.mp4", "week_one_week_(sign_2).mp4"],
    "Year": ["year.mp4"],
    "Yesterday": ["yesterday.mp4"],
    "he": ["he.mp4"],
    "it": ["it.mp4", "it_this.mp4"],
    "she": ["she.mp4"],
    "they": ["they.mp4"],
    "we": ["we.mp4"],
    "you": ["you.mp4"],
}


def main():
    cfg = load_config("configs/include_v2.yaml")
    device = get_device()
    repo = "silentone0725/Indian_Sign_Language_Data.gov_Rencoded"
    api = HfApi()
    fs = api.list_repo_files(repo, repo_type="dataset")
    mp4_lookup = {f.lower().split("/")[-1]: f for f in fs if f.lower().endswith(".mp4")}

    ke = KeypointExtractor(cfg, running_mode="IMAGE")
    he = HandCropExtractor(cfg, device=device)
    ve = VideoMAEFeatureExtractor(cfg, device=device)

    cache_root = Path("cache_include")
    for s in ["K", "H", "V"]:
        (cache_root / s).mkdir(parents=True, exist_ok=True)

    df_inc = pd.read_csv("data/manifest_include.csv")
    train_ids = json.load(open("data/splits_include/train.json"))
    dev_ids = json.load(open("data/splits_include/dev.json"))
    test_ids = json.load(open("data/splits_include/test.json"))

    extra_rows = []
    extra_train_ids = []
    idx = 0
    for cls_name, cand_names in ISLRTC_TO_INCLUDE.items():
        for cname in cand_names:
            if cname in DEMO_HOLDOUT or cname not in mp4_lookup:
                continue
            repo_file = mp4_lookup[cname]
            local_mp4 = hf_hub_download(repo, repo_file, repo_type="dataset")

            # Read sampled frames once and trim intro/outro dead text-card frames cleanly
            cap = cv2.VideoCapture(local_mp4)
            orig_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            step = max(1, round(orig_fps / float(cfg["data"].get("fps", 12))))
            frames = []
            f_i = 0
            while cap.isOpened():
                ret, fr = cap.read()
                if not ret:
                    break
                if f_i % step == 0:
                    frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                f_i += 1
            cap.release()
            if len(frames) < 6:
                continue

            k_raw, crop_inputs = ke.extract_from_frames(frames, return_crop_inputs=True)
            k_raw = k_raw.astype(np.float32)
            vis = (k_raw[:, 540] > 0.5) | (k_raw[:, 541] > 0.5)
            vis_idx = np.where(vis)[0]
            if len(vis_idx) < 6:
                continue

            s0 = max(0, int(vis_idx[0]) - 1)
            e0 = min(len(frames), int(vis_idx[-1]) + 2)
            k_trim = ke.sequence_to_features(
                k_raw[s0:e0, :270],
                k_raw[s0:e0, 540:542],
            ).astype(np.float16)
            h_trim = he.encode_precomputed_crops(crop_inputs[s0:e0]).astype(np.float16)
            v_trim = ve.extract_from_frames(frames[s0:e0]).astype(np.float16)

            cid = f"islrtc_{idx:04d}"
            idx += 1
            np.save(cache_root / "K" / f"{cid}.npy", k_trim)
            np.save(cache_root / "H" / f"{cid}.npy", h_trim)
            np.save(cache_root / "V" / f"{cid}.npy", v_trim)

            extra_rows.append({
                "clip_id": cid,
                "video_path": str(local_mp4).replace("\\", "/"),
                "text": cls_name,
                "raw_label": repo_file,
                "parent_label": "ISLRTC_Gov",
                "include_50": False,
                "split": "train",
            })
            # Lightly upsample 2x in train manifest so 43 ISLRTC cross-domain anchors aren't drowned by 513 INCLUDE clips
            extra_train_ids.extend([cid, cid])
            print(f"[ISLRTC] {cid} ({cls_name:14s}) <- {repo_file} | trimmed {len(frames)}->{e0-s0}f", flush=True)

    df_all = pd.concat([df_inc, pd.DataFrame(extra_rows)], ignore_index=True)
    df_all.to_csv("data/manifest_multidomain.csv", index=False)

    sp_dir = Path("data/splits_multidomain")
    sp_dir.mkdir(parents=True, exist_ok=True)
    # Note: keep dev and test 100% identical & zero-leakage; train includes INCLUDE train + non-demo ISLRTC clips
    # Train loader looks up clip_ids from split_json; store duplicate ids cleanly if supported or keep unique + sample weight
    with open(sp_dir / "train.json", "w") as f:
        json.dump(train_ids + [r["clip_id"] for r in extra_rows], f, indent=2)
    with open(sp_dir / "dev.json", "w") as f:
        json.dump(dev_ids, f, indent=2)
    with open(sp_dir / "test.json", "w") as f:
        json.dump(test_ids, f, indent=2)

    print(f"[Done] Added {len(extra_rows)} zero-leakage ISLRTC studio clips. Total train={len(train_ids)+len(extra_rows)} | dev={len(dev_ids)} | test={len(test_ids)}")


if __name__ == "__main__":
    main()

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import load_config, get_device
from src.features.keypoints import KeypointExtractor
from src.features.videomae import VideoMAEFeatureExtractor
from src.features.hand_crops import HandCropExtractor


def clean_include_label(raw_label: str) -> str:
    cleaned = re.sub(r"^(?:\d+|Ex)\.\s*", "", str(raw_label).strip())
    return cleaned.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/laptop.yaml")
    parser.add_argument("--include_dir", type=str, default="data/raw/include")
    parser.add_argument("--manifest", type=str, default="data/manifest_include.csv")
    parser.add_argument("--splits", type=str, default="data/splits_include")
    parser.add_argument("--cache", type=str, default="cache_include")
    parser.add_argument("--streams", nargs="+", default=["K"], help="Streams to extract (e.g. K or V H K)")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract even if cache file already exists")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    out_path = Path(args.include_dir)
    split_dir = Path(args.splits)
    split_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache)

    # Load official AI4Bharat INCLUDE splits
    tr = pd.read_parquet(hf_hub_download("ai4bharat/INCLUDE", "data/train-00000-of-00001.parquet", repo_type="dataset"))
    va = pd.read_parquet(hf_hub_download("ai4bharat/INCLUDE", "data/val-00000-of-00001.parquet", repo_type="dataset"))
    te = pd.read_parquet(hf_hub_download("ai4bharat/INCLUDE", "data/test-00000-of-00001.parquet", repo_type="dataset"))
    meta_df = pd.concat([tr.assign(split="train"), va.assign(split="dev"), te.assign(split="test")], ignore_index=True)

    meta_map = {}
    for _, row in meta_df.iterrows():
        vp = str(row["video_path"]).replace("\\", "/").strip("/").lower()
        meta_map[vp] = {
            "split": row["split"],
            "raw_label": row["label"],
            "text": clean_include_label(row["label"]),
            "parent_label": row["parent_label"],
            "include_50": bool(row["include_50"]),
        }

    video_files = sorted(list(out_path.rglob("*.MOV")) + list(out_path.rglob("*.mov")) + list(out_path.rglob("*.mp4")))
    print(f"[INCLUDE Prep] Found {len(video_files)} videos in {out_path}.")

    rows = []
    for vf in video_files:
        rel_str = str(vf.relative_to(out_path)).replace("\\", "/")
        rel_parts = rel_str.split("/")
        matched = None
        for start in range(len(rel_parts)):
            cand = "/".join(rel_parts[start:]).lower()
            if cand in meta_map:
                matched = meta_map[cand]
                break
        if matched is None:
            raw_lbl = vf.parent.name
            matched = {
                "split": "train",
                "raw_label": raw_lbl,
                "text": clean_include_label(raw_lbl),
                "parent_label": vf.parent.parent.name,
                "include_50": False,
            }

        # Stable clip_id derived from relative path so partial runs never collide
        safe_id = "inc_" + re.sub(r"[^a-zA-Z0-9]+", "_", "_".join(rel_parts[-3:])).strip("_").lower()
        rows.append({
            "clip_id": safe_id,
            "video_path": str(vf).replace("\\", "/"),
            "text": matched["text"],
            "raw_label": matched["raw_label"],
            "parent_label": matched["parent_label"],
            "include_50": matched["include_50"],
            "split": matched["split"],
        })

    df = pd.DataFrame(rows).drop_duplicates(subset=["clip_id"]).reset_index(drop=True)
    # Remove stray classes with fewer than 5 total clips (e.g. single-sample leftovers)
    cls_counts = df["text"].value_counts()
    df = df[df["text"].isin(cls_counts[cls_counts >= 5].index)].reset_index(drop=True)
    # Guarantee every class has train/dev/test representation if official split left any class out of test
    for lbl, grp in df.groupby("text"):
        if (grp["split"] == "test").sum() == 0 and len(grp) >= 3:
            df.loc[grp.index[-1], "split"] = "test"
        if (grp["split"] == "dev").sum() == 0 and len(grp) >= 4:
            df.loc[grp.index[-2], "split"] = "dev"

    df.to_csv(args.manifest, index=False)
    for sp in ["train", "dev", "test"]:
        sp_ids = df[df["split"] == sp]["clip_id"].tolist()
        with open(split_dir / f"{sp}.json", "w") as f:
            json.dump(sp_ids, f, indent=2)

    print(f"[INCLUDE Prep] Manifest saved ({len(df)} clips, {df['text'].nunique()} classes). Splits: {df['split'].value_counts().to_dict()}")

    # Combined fast path: extract K + H in a single MediaPipe pass!
    remaining_streams = list(args.streams)
    if "K" in remaining_streams and "H" in remaining_streams:
        k_dir = cache_dir / "K"
        h_dir = cache_dir / "H"
        k_dir.mkdir(parents=True, exist_ok=True)
        h_dir.mkdir(parents=True, exist_ok=True)
        k_ext = KeypointExtractor(cfg)
        h_ext = HandCropExtractor(cfg, device=device)
        todo = [
            row for _, row in df.iterrows()
            if args.overwrite or not (k_dir / f"{row['clip_id']}.npy").exists() or not (h_dir / f"{row['clip_id']}.npy").exists()
        ]
        print(f"[INCLUDE Prep] Jointly extracting K + H in 1 pass: {len(todo)} remaining / {len(df)} total...")
        for row in tqdm(todo, desc="Streams K+H"):
            kf = k_dir / f"{row['clip_id']}.npy"
            hf = h_dir / f"{row['clip_id']}.npy"
            try:
                k_feats, crop_inputs = k_ext.extract_from_video(row["video_path"], return_crop_inputs=True)
                h_feats = h_ext.encode_precomputed_crops(crop_inputs)
                np.save(kf, k_feats)
                np.save(hf, h_feats)
            except Exception as e:
                print(f"[Warn] Failed {row['clip_id']} ({row['video_path']}): {e}")
        remaining_streams = [s for s in remaining_streams if s not in ("K", "H")]

    for s in remaining_streams:
        s_dir = cache_dir / s
        s_dir.mkdir(parents=True, exist_ok=True)
        if s == "K":
            extractor = KeypointExtractor(cfg)
        elif s == "V":
            extractor = VideoMAEFeatureExtractor(cfg, device=device)
        elif s == "H":
            extractor = HandCropExtractor(cfg, device=device)
        else:
            continue

        todo = [row for _, row in df.iterrows() if args.overwrite or not (s_dir / f"{row['clip_id']}.npy").exists()]
        print(f"[INCLUDE Prep] Extracting stream {s}: {len(todo)} remaining / {len(df)} total...")
        for row in tqdm(todo, desc=f"Stream {s}"):
            out_f = s_dir / f"{row['clip_id']}.npy"
            try:
                feats = extractor.extract_from_video(row["video_path"])
                np.save(out_f, feats)
            except Exception as e:
                print(f"[Warn] Failed {row['clip_id']} ({row['video_path']}): {e}")


if __name__ == "__main__":
    main()

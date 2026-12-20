import argparse
import os
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from tqdm import tqdm
from src.utils import load_config, get_device
from src.features.keypoints import KeypointExtractor
from src.features.videomae import VideoMAEFeatureExtractor
from src.features.hand_crops import HandCropExtractor


def extract_features_for_stream(config_path: str, stream: str, manifest: str = "data/manifest.csv", limit: int = None):
    cfg = load_config(config_path)
    manifest_path = Path(manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run data preparation first.")

    df = pd.read_csv(manifest_path)
    if limit is not None:
        df = df.iloc[:limit]

    out_dir = Path("cache") / stream
    out_dir.mkdir(parents=True, exist_ok=True)
    failed_log = Path("cache") / "failed.txt"

    # Initialize extractor
    device = get_device()
    if stream == "K":
        extractor = KeypointExtractor(cfg)
    elif stream == "V":
        extractor = VideoMAEFeatureExtractor(cfg, device=device)
    elif stream == "H":
        extractor = HandCropExtractor(cfg, device=device)
    else:
        raise ValueError(f"Unknown stream: {stream}")

    print(f"\n--- Extracting Stream {stream} for {len(df)} clips ---")
    skipped = 0
    success = 0
    failed = 0

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Stream {stream}"):
        clip_id = str(row["clip_id"])
        video_path = row["video_path"]
        target_path = out_dir / f"{clip_id}.npy"

        # Resumability: skip if already extracted
        if target_path.exists():
            skipped += 1
            continue

        if not os.path.exists(video_path):
            with open(failed_log, "a") as f:
                f.write(f"{clip_id}\t{stream}\tFile not found: {video_path}\n")
            failed += 1
            continue

        try:
            feats = extractor.extract_from_video(video_path)
            # Store as fp16 for low disk space and fast loading
            np.save(target_path, feats.astype(np.float16))
            success += 1
        except Exception as e:
            with open(failed_log, "a") as f:
                f.write(f"{clip_id}\t{stream}\t{str(e)}\n")
            failed += 1

    print(f"Extraction finished: {success} newly extracted, {skipped} skipped, {failed} failed.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/laptop.yaml")
    parser.add_argument("--stream", type=str, required=True, choices=["K", "V", "H"])
    parser.add_argument("--manifest", type=str, default="data/manifest.csv")
    parser.add_argument("--limit", type=int, default=None, help="Extract for subset of N clips (smoke testing)")
    args = parser.parse_args()
    extract_features_for_stream(args.config, args.stream, args.manifest, args.limit)

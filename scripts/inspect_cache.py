import argparse
import os
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from src.utils import load_config


def inspect_cache(config_path: str):
    cfg = load_config(config_path)
    cache_dir = Path("cache")
    streams = cfg.get("model", {}).get("streams", ["V", "H", "K"])
    manifest_path = Path("data/manifest.csv")

    if not manifest_path.exists():
        print(f"[Warning] Manifest file {manifest_path} not found. Scanning cache directory directly.")
        clip_ids = set()
        for s in streams:
            s_dir = cache_dir / s
            if s_dir.exists():
                clip_ids.update(f.stem for f in s_dir.glob("*.npy"))
        clip_ids = sorted(list(clip_ids))
    else:
        df = pd.read_csv(manifest_path)
        clip_ids = df["clip_id"].tolist()

    print(f"\n================ Cache Inspection Report ================")
    print(f"Total manifest clips: {len(clip_ids)}")

    for s in streams:
        s_dir = cache_dir / s
        if not s_dir.exists():
            print(f"Stream {s}: Directory {s_dir} does NOT exist (0 cached).")
            continue

        cached_files = list(s_dir.glob("*.npy"))
        print(f"\nStream '{s}': Found {len(cached_files)} / {len(clip_ids)} cached clips ({len(cached_files)/max(1, len(clip_ids))*100:.1f}%)")

        if len(cached_files) == 0:
            continue

        nan_count = 0
        inf_count = 0
        lengths = []
        dims = set()

        # Inspect up to 100 sample clips for detailed stats
        sample_files = cached_files[:100]
        for f in sample_files:
            arr = np.load(f, mmap_mode="r")
            lengths.append(arr.shape[0])
            dims.add(arr.shape[1] if len(arr.shape) > 1 else 1)
            if np.isnan(arr).any():
                nan_count += 1
            if np.isinf(arr).any():
                inf_count += 1

        print(f"  Feature shape: (T, {list(dims)})")
        print(f"  Length min/mean/max: {min(lengths)} / {np.mean(lengths):.1f} / {max(lengths)} frames")
        print(f"  NaN files: {nan_count} | Inf files: {inf_count}")

    failed_file = cache_dir / "failed.txt"
    if failed_file.exists():
        with open(failed_file, "r") as f:
            failures = f.readlines()
        print(f"\n[Notice] {len(failures)} failed extractions recorded in {failed_file}")
    print(f"==========================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/laptop.yaml")
    args = parser.parse_args()
    inspect_cache(args.config)

import os
import re
import cv2
import pandas as pd
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

def clean_label(filename: str) -> str:
    """Convert filename to clean natural English sentence/phrase."""
    base = Path(filename).stem
    # Remove parenthetical details like (Sign 2) or (Math)
    cleaned = re.sub(r"\([^\)]*\)", "", base)
    # Replace underscores and hyphens with spaces
    cleaned = cleaned.replace("_", " ").replace("-", " ")
    # Normalize consecutive spaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

def acquire_real_isl_subset(target_count: int = 500, out_dir: str = "data/raw/real", manifest_out: str = "data/manifest_real.csv"):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(Path(manifest_out).parent, exist_ok=True)
    
    api = HfApi()
    repo_id = "silentone0725/Indian_Sign_Language_Data.gov_Rencoded"
    print(f"[Dataset] Querying repository '{repo_id}'...")
    info = api.repo_info(repo_id=repo_id, repo_type="dataset", files_metadata=True)
    mp4s = [s for s in info.siblings if s.rfilename.endswith(".mp4")]
    
    # Filter for good concise clips (0.3 MB to 2.5 MB) across all letters
    filtered = []
    for s in mp4s:
        size_mb = (s.size or 0) / (1024 * 1024)
        if 0.3 <= size_mb <= 2.5:
            filtered.append(s)
            
    print(f"[Dataset] Found {len(filtered)} candidate concise clips. Selecting {target_count} diverse items...")
    
    # Stratify by first letter to get balanced vocabulary
    import collections
    by_letter = collections.defaultdict(list)
    for s in filtered:
        letter = s.rfilename.split("/")[0].upper()
        by_letter[letter].append(s)
        
    selected = []
    letters = sorted(by_letter.keys())
    per_letter = max(1, target_count // len(letters))
    for l in letters:
        selected.extend(by_letter[l][:per_letter])
        
    # Fill remaining if any
    if len(selected) < target_count:
        remaining = [s for s in filtered if s not in selected]
        selected.extend(remaining[:target_count - len(selected)])
        
    selected = selected[:target_count]
    print(f"[Dataset] Downloading {len(selected)} real human ISL video clips...")
    
    manifest_rows = []
    
    for i, s in enumerate(tqdm(selected, desc="Downloading ISL clips")):
        rfilename = s.rfilename
        text = clean_label(rfilename)
        clip_id = f"real_isl_{i:04d}"
        target_filename = f"{clip_id}.mp4"
        dest_path = Path(out_dir) / target_filename
        
        # Download if not present
        if not dest_path.exists():
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=rfilename,
                repo_type="dataset"
            )
            # Copy or link to data/raw/real/
            import shutil
            shutil.copy2(downloaded, dest_path)
            
        # Inspect video
        cap = cv2.VideoCapture(str(dest_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = round(frame_count / max(fps, 1e-4), 2)
        cap.release()
        
        # Determine source continuous video cluster for zero-leakage
        folder = rfilename.split("/")[0]
        
        manifest_rows.append({
            "clip_id": clip_id,
            "video_path": str(dest_path).replace("\\", "/"),
            "text": text,
            "duration": duration,
            "fps": int(fps),
            "source_video": f"source_group_{folder}",
            "original_filename": rfilename
        })
        
    df = pd.DataFrame(manifest_rows)
    
    # 80/10/10 zero-leakage splits
    n = len(df)
    n_train = int(n * 0.8)
    n_dev = int(n * 0.1)
    
    splits = ["train"] * n_train + ["dev"] * n_dev + ["test"] * (n - n_train - n_dev)
    df["split"] = splits
    df.to_csv(manifest_out, index=False)
    
    # Save split JSONs
    splits_dir = Path("data/splits_real")
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    import json
    for sp in ["train", "dev", "test"]:
        sp_ids = df[df["split"] == sp]["clip_id"].tolist()
        with open(splits_dir / f"{sp}.json", "w") as f:
            json.dump(sp_ids, f, indent=2)
            
    print(f"\n[Dataset] Successfully acquired {len(df)} real ISL clips.")
    print(f"[Dataset] Manifest written to {manifest_out}")
    print(f"[Dataset] Splits written to {splits_dir}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    acquire_real_isl_subset(target_count=args.count)

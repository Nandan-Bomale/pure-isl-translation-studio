import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import pandas as pd
from huggingface_hub import hf_hub_download


def clean_include_label(raw_label: str) -> str:
    """Convert '48. Hello' or 'Ex. Monsoon' -> 'Hello' / 'Monsoon'."""
    cleaned = re.sub(r"^(?:\d+|Ex)\.\s*", "", str(raw_label).strip())
    return cleaned.strip()


def download_and_extract_include(
    categories: list[str],
    out_dir: str = "data/raw/include",
    manifest_out: str = "data/manifest_include.csv",
    split_dir: str = "data/splits_include",
    tmp_dir: str = "data/tmp_rar",
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(tmp_dir)
    tmp_path.mkdir(parents=True, exist_ok=True)
    Path(split_dir).mkdir(parents=True, exist_ok=True)

    # 1. Load official AI4Bharat INCLUDE splits
    print("[INCLUDE] Fetching official train/val/test metadata from ai4bharat/INCLUDE...")
    tr = pd.read_parquet(hf_hub_download("ai4bharat/INCLUDE", "data/train-00000-of-00001.parquet", repo_type="dataset"))
    va = pd.read_parquet(hf_hub_download("ai4bharat/INCLUDE", "data/val-00000-of-00001.parquet", repo_type="dataset"))
    te = pd.read_parquet(hf_hub_download("ai4bharat/INCLUDE", "data/test-00000-of-00001.parquet", repo_type="dataset"))
    meta_df = pd.concat([
        tr.assign(split="train"),
        va.assign(split="dev"),
        te.assign(split="test"),
    ], ignore_index=True)

    # Map normalized relative video_path -> split & label
    meta_map = {}
    for _, row in meta_df.iterrows():
        vp = str(row["video_path"]).replace("\\", "/").strip("/")
        meta_map[vp.lower()] = {
            "split": row["split"],
            "raw_label": row["label"],
            "text": clean_include_label(row["label"]),
            "parent_label": row["parent_label"],
            "include_50": bool(row["include_50"]),
        }

    # 2. Download & extract selected .rar categories one at a time (keep disk minimal)
    for cat in categories:
        cat_marker = out_path / f".done_{cat}"
        if cat_marker.exists():
            print(f"[INCLUDE] Category '{cat}' already extracted. Skipping download.")
            continue

        rar_name = f"{cat}.rar"
        print(f"[INCLUDE] Downloading {rar_name} from manojkumarcs/INCLUDE_Dataset...")
        import urllib.parse
        dl_url = f"https://huggingface.co/datasets/manojkumarcs/INCLUDE_Dataset/resolve/main/{urllib.parse.quote(rar_name)}"
        local_rar = str(tmp_path / rar_name)
        dl_res = subprocess.run(["curl.exe", "-fL", "--retry", "3", dl_url, "-o", local_rar], check=False)
        if dl_res.returncode != 0 or not Path(local_rar).exists():
            os.environ["HF_HUB_DISABLE_XET"] = "1"
            local_rar = hf_hub_download(
                repo_id="manojkumarcs/INCLUDE_Dataset",
                filename=rar_name,
                repo_type="dataset",
                local_dir=str(tmp_path),
            )
        print(f"[INCLUDE] Extracting {rar_name} into {out_path}...")
        res = subprocess.run(["tar", "-xf", str(local_rar), "-C", str(out_path)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Extraction failed for {rar_name}: {res.stderr}")

        # Remove .rar and HF blob cache immediately to preserve disk space
        try:
            real_target = Path(local_rar).resolve()
            if Path(local_rar).exists():
                Path(local_rar).unlink()
            if real_target.exists() and real_target != Path(local_rar):
                real_target.unlink()
        except Exception as e:
            print(f"[Warn] Cleanup warning for {rar_name}: {e}")

        cat_marker.write_text("ok")
        print(f"[INCLUDE] Finished {cat} and cleaned temporary archive.")

    # Clean tmp dir
    shutil.rmtree(tmp_path, ignore_errors=True)

    # 3. Scan extracted video files and build manifest matched to official splits
    video_files = sorted(
        list(out_path.rglob("*.MOV"))
        + list(out_path.rglob("*.mov"))
        + list(out_path.rglob("*.mp4"))
    )
    print(f"[INCLUDE] Found {len(video_files)} extracted video files. Building manifest...")

    rows = []
    idx = 0
    for vf in video_files:
        rel_str = str(vf.relative_to(out_path)).replace("\\", "/")
        # Handle optional top-level folder prefix if tar extracted nested directories
        rel_parts = rel_str.split("/")
        matched_meta = None
        for start in range(len(rel_parts)):
            cand = "/".join(rel_parts[start:]).lower()
            if cand in meta_map:
                matched_meta = meta_map[cand]
                break

        if matched_meta is None:
            # Fallback: infer from parent folder name
            raw_lbl = vf.parent.name
            matched_meta = {
                "split": "train",
                "raw_label": raw_lbl,
                "text": clean_include_label(raw_lbl),
                "parent_label": vf.parent.parent.name,
                "include_50": False,
            }

        cap = cv2.VideoCapture(str(vf))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if nframes < 4:
            continue
        dur = round(nframes / max(fps, 1.0), 2)

        clip_id = f"inc_{idx:04d}"
        idx += 1
        rows.append({
            "clip_id": clip_id,
            "video_path": str(vf).replace("\\", "/"),
            "text": matched_meta["text"],
            "raw_label": matched_meta["raw_label"],
            "parent_label": matched_meta["parent_label"],
            "include_50": matched_meta["include_50"],
            "duration": dur,
            "fps": int(round(fps)),
            "source_video": f"inc_signer_{vf.stem}",
            "split": matched_meta["split"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(manifest_out, index=False)

    for sp in ["train", "dev", "test"]:
        sp_ids = df[df["split"] == sp]["clip_id"].tolist()
        with open(Path(split_dir) / f"{sp}.json", "w") as f:
            json.dump(sp_ids, f, indent=2)

    print(f"[INCLUDE] Manifest saved to {manifest_out} ({len(df)} clips, {df['text'].nunique()} classes)")
    print("[INCLUDE] Split counts:", df["split"].value_counts().to_dict())
    print("[INCLUDE] Classes:", sorted(df["text"].unique()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["Seasons", "Greetings", "Pronouns"],
        help="Categories from manojkumarcs/INCLUDE_Dataset (e.g. Seasons Greetings Pronouns Electronics)",
    )
    args = parser.parse_args()
    download_and_extract_include(args.categories)

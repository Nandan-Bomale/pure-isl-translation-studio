import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features.keypoints import UPPER_POSE_INDICES, FACE_SUBSET, KeypointExtractor


def clean_csltr_sentence(filename: str) -> str:
    stem = Path(filename).stem
    # Extract leading UPPERCASE sentence tokens before '_MVI_' or lowercase video variant tags
    tokens = stem.split("_")
    sent_tokens = []
    for tok in tokens:
        if tok == "MVI" or (any(c.islower() for c in tok)) or tok.isdigit():
            break
        sent_tokens.append(tok)
    if not sent_tokens:
        base = re.sub(r"_MVI_\d+$", "", stem)
        sent_tokens = [w for w in base.split("_") if w]
    words = " ".join(sent_tokens).strip().lower()
    return words.capitalize()


def convert_258_to_542(arr: np.ndarray) -> np.ndarray:
    """Convert MediaPipe Holistic 258-d (33*4 pose + 21*3 lh + 21*3 rh) to normalized 542-d Stream K."""
    t_len = arr.shape[0]
    pose = arr[:, :132].reshape(t_len, 33, 4)
    lh = arr[:, 132:195].reshape(t_len, 21, 3)
    rh = arr[:, 195:258].reshape(t_len, 21, 3)

    coords_list = []
    vis_list = []

    for t in range(t_len):
        ls = pose[t, 11, :3].astype(np.float32)
        rs = pose[t, 12, :3].astype(np.float32)
        ls_v = float(pose[t, 11, 3])
        rs_v = float(pose[t, 12, 3])
        dist_2d = float(np.linalg.norm(ls[:2] - rs[:2]))
        if min(ls_v, rs_v) >= 0.3 and dist_2d > 0.06:
            mid_xy = (ls[:2] + rs[:2]) / 2.0
            pose_z_ref = float((ls[2] + rs[2]) / 2.0)
            shoulder_width = dist_2d
            pose_arr = pose[t, UPPER_POSE_INDICES, :3].astype(np.float32)
            pose_arr[:, :2] = (pose_arr[:, :2] - mid_xy) / shoulder_width
            pose_arr[:, 2] = (pose_arr[:, 2] - pose_z_ref) / shoulder_width
        else:
            mid_xy = np.array([0.5, 0.5], dtype=np.float32)
            shoulder_width = 0.28
            pose_arr = np.zeros((len(UPPER_POSE_INDICES), 3), dtype=np.float32)

        lh_t = lh[t].astype(np.float32)
        rh_t = rh[t].astype(np.float32)
        lh_vis = 1.0 if np.linalg.norm(lh_t) > 1e-5 else 0.0
        rh_vis = 1.0 if np.linalg.norm(rh_t) > 1e-5 else 0.0

        if lh_vis > 0.5:
            lh_arr = lh_t.copy()
            lh_arr[:, :2] = (lh_arr[:, :2] - mid_xy) / shoulder_width
            lh_arr[:, 2] = (lh_arr[:, 2] - lh_arr[0, 2]) / shoulder_width
        else:
            lh_arr = np.zeros((21, 3), dtype=np.float32)

        if rh_vis > 0.5:
            rh_arr = rh_t.copy()
            rh_arr[:, :2] = (rh_arr[:, :2] - mid_xy) / shoulder_width
            rh_arr[:, 2] = (rh_arr[:, 2] - rh_arr[0, 2]) / shoulder_width
        else:
            rh_arr = np.zeros((21, 3), dtype=np.float32)

        face_arr = np.zeros((len(FACE_SUBSET), 3), dtype=np.float32)
        all_pts = np.concatenate([pose_arr, lh_arr, rh_arr, face_arr], axis=0)
        coords_list.append(all_pts.flatten())
        vis_list.append([lh_vis, rh_vis])

    coords_arr = np.array(coords_list, dtype=np.float32)
    vis_arr = np.array(vis_list, dtype=np.float32)
    return KeypointExtractor.sequence_to_features(coords_arr, vis_arr)


def main():
    raw_dir = Path("data/isl_csltr_raw")
    cache_k = Path("cache_csltr/K")
    cache_k.mkdir(parents=True, exist_ok=True)
    split_dir = Path("data/splits_csltr")
    split_dir.mkdir(parents=True, exist_ok=True)

    npy_files = sorted(raw_dir.glob("*.npy"))
    print(f"[CSLTR] Found {len(npy_files)} extracted sentence files.")

    rows = []
    for i, p in enumerate(npy_files):
        arr = np.load(p)
        if arr.ndim != 2 or arr.shape[1] != 258 or arr.shape[0] < 4:
            continue
        feat_542 = convert_258_to_542(arr)
        clip_id = f"csltr_{i:04d}"
        np.save(cache_k / f"{clip_id}.npy", feat_542)
        text = clean_csltr_sentence(p.name)
        rows.append({
            "clip_id": clip_id,
            "original_file": p.name,
            "text": text,
            "frames": int(arr.shape[0]),
        })

    df = pd.DataFrame(rows)
    # Keep classes with >= 5 samples for clean multi-signer train/dev/test splits
    counts = df["text"].value_counts()
    valid_texts = set(counts[counts >= 5].index)
    df = df[df["text"].isin(valid_texts)].reset_index(drop=True)

    # Stratified split per sentence (~1 test, ~1 dev, rest train per class -> multi-signer eval)
    tr_ids, dv_ids, te_ids = [], [], []
    splits_col = [""] * len(df)
    for text, grp in df.groupby("text"):
        idxs = grp.index.tolist()
        # Deterministic shuffle
        rng = np.random.RandomState(42)
        rng.shuffle(idxs)
        te_i = idxs[0]
        dv_i = idxs[1]
        tr_is = idxs[2:]
        splits_col[te_i] = "test"
        splits_col[dv_i] = "dev"
        for ti in tr_is:
            splits_col[ti] = "train"
        te_ids.append(df.loc[te_i, "clip_id"])
        dv_ids.append(df.loc[dv_i, "clip_id"])
        tr_ids.extend(df.loc[tr_is, "clip_id"].tolist())

    df["split"] = splits_col
    df.to_csv("data/manifest_csltr.csv", index=False)

    for sp, ids in [("train", tr_ids), ("dev", dv_ids), ("test", te_ids)]:
        with open(split_dir / f"{sp}.json", "w") as f:
            json.dump(ids, f, indent=2)

    print(f"[CSLTR] Prepared {len(df)} clips across {df['text'].nunique()} multi-signer sentences.")
    print(f"[CSLTR] Splits -> Train: {len(tr_ids)}, Dev: {len(dv_ids)}, Test: {len(te_ids)}")


if __name__ == "__main__":
    main()

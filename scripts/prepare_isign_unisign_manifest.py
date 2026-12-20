"""Merge pre-extracted iSign poses (dassatya/isign-dataset) with curated ISL manifest without train/test leakage."""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd


def _video_root(uid: str) -> str:
    if "--" in uid:
        return uid.split("--", 1)[0]
    return uid.rsplit("-", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--isign-dir", default="data/isign_dassatya")
    parser.add_argument("--base-manifest", default="data/manifest_unisign_isl.csv")
    parser.add_argument("--out", default="data/manifest_unisign_isl_plus_isign.csv")
    args = parser.parse_args()

    isign_dir = Path(args.isign_dir)
    pose_dir = isign_dir / "poses"
    pose_files: Dict[str, Path] = {p.stem: p for p in pose_dir.rglob("*.npy")}
    print(f"[Manifest] Found {len(pose_files)} iSign .npy pose files in {pose_dir}")

    uid_to_text: Dict[str, str] = {}
    for csv_name in ("iSign_data.csv", "train.csv", "val.csv", "test.csv"):
        cp = isign_dir / csv_name
        if cp.exists():
            df_c = pd.read_csv(cp)
            if {"uid", "text"}.issubset(df_c.columns):
                for u, t in zip(df_c["uid"], df_c["text"]):
                    su, st = str(u).strip(), str(t).strip()
                    if su and st and st.lower() != "nan":
                        uid_to_text[su] = st

    base_df = pd.read_csv(args.base_manifest)
    base_df = base_df[base_df["cache_path"].map(lambda p: os.path.exists(str(p)))].reset_index(drop=True)
    rows: List[Dict[str, object]] = base_df.to_dict("records")
    seen_ids: Set[str] = {str(r["clip_id"]) for r in rows}

    # Include ISL-CSLTR & INCLUDE replay caches when present on disk
    for extra_csv, prefix_dir in (("data/manifest_csltr.csv", "cache_csltr/K"), ("data/manifest_include.csv", "cache_include/K")):
        if os.path.exists(extra_csv):
            edf = pd.read_csv(extra_csv)
            for _, er in edf.iterrows():
                cid = str(er["clip_id"])
                cp = os.path.join(prefix_dir, f"{cid}.npy")
                if os.path.exists(cp) and cid not in seen_ids:
                    sp = str(er.get("split", "train"))
                    if sp == "test":
                        sp = "test_vocab"
                    rows.append({
                        "clip_id": cid,
                        "cache_path": cp.replace("\\", "/"),
                        "text": str(er["text"]).strip(),
                        "split": sp,
                        "is_sentence": 1 if "csltr" in prefix_dir else 0,
                        "source": "isl_csltr" if "csltr" in prefix_dir else "include",
                    })
                    seen_ids.add(cid)

    # Build held-out video roots from inferno12123 val.csv + test.csv
    heldout_vids: Set[str] = set()
    val_uids: Dict[str, str] = {}
    test_uids: Dict[str, str] = {}
    for csv_name, target_dict in (("val.csv", val_uids), ("test.csv", test_uids)):
        cp = isign_dir / csv_name
        if cp.exists():
            dfc = pd.read_csv(cp)
            for u, t in zip(dfc["uid"], dfc["text"]):
                su, st = str(u).strip(), str(t).strip()
                if su and st and st.lower() != "nan":
                    heldout_vids.add(_video_root(su))
                    if su in pose_files:
                        target_dict[su] = st

    n_val, n_test, n_train = 0, 0, 0
    for u, st in val_uids.items():
        if u not in seen_ids:
            rows.append({
                "clip_id": u,
                "cache_path": str(pose_files[u]),
                "text": st,
                "split": "dev",
                "is_sentence": 1,
                "source": "isign_val",
            })
            seen_ids.add(u)
            n_val += 1

    for u, st in test_uids.items():
        if u not in seen_ids:
            rows.append({
                "clip_id": u,
                "cache_path": str(pose_files[u]),
                "text": st,
                "split": "test_isign",
                "is_sentence": 1,
                "source": "isign_test",
            })
            seen_ids.add(u)
            n_test += 1

    # Add remaining matched iSign poses strictly disjoint from val/test video roots
    for u, pf in sorted(pose_files.items()):
        if u in seen_ids or u not in uid_to_text:
            continue
        vr = _video_root(u)
        if vr in heldout_vids:
            continue
        rows.append({
            "clip_id": u,
            "cache_path": str(pf),
            "text": uid_to_text[u],
            "split": "train",
            "is_sentence": 1,
            "source": "isign_train",
        })
        seen_ids.add(u)
        n_train += 1

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False)
    print(f"[Manifest] Saved {len(out_df)} total rows -> {args.out}")
    print(f"  Added iSign: train={n_train}, dev={n_val}, test_isign={n_test}")
    print(out_df["split"].value_counts().to_dict())


if __name__ == "__main__":
    main()

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features.keypoints import KeypointExtractor


def stitch_k_sequences(seqs: List[np.ndarray], transition_frames: int = 4) -> np.ndarray:
    """Concatenate (T_i, 542) coordinate sequences with smooth cubic/linear transition frames and recompute velocity."""
    coord_chunks = []
    vis_chunks = []
    for idx, s in enumerate(seqs):
        coords = s[:, :270].astype(np.float32)
        vis = s[:, 540:542].astype(np.float32)
        if idx > 0 and transition_frames > 0:
            prev_end = coord_chunks[-1][-1:]
            next_start = coords[:1]
            alphas = np.linspace(0.0, 1.0, transition_frames + 2, dtype=np.float32)[1:-1, None]
            # Cosine ease transition between end of previous sign and start of next sign
            alphas = 0.5 * (1.0 - np.cos(np.pi * alphas))
            trans_c = (1.0 - alphas) * prev_end + alphas * next_start
            trans_v = np.zeros((transition_frames, 2), dtype=np.float32)
            coord_chunks.append(trans_c)
            vis_chunks.append(trans_v)
        coord_chunks.append(coords)
        vis_chunks.append(vis)

    all_c = np.concatenate(coord_chunks, axis=0)
    all_v = np.concatenate(vis_chunks, axis=0)
    return KeypointExtractor.sequence_to_features(all_c, all_v)


def stitch_generic_sequences(seqs: List[np.ndarray], gap_frames: int = 1) -> np.ndarray:
    chunks = []
    for idx, s in enumerate(seqs):
        if idx > 0 and gap_frames > 0:
            bridge = 0.5 * (chunks[-1][-1:] + s[:1])
            chunks.append(np.repeat(bridge, gap_frames, axis=0))
        chunks.append(s.astype(np.float32))
    return np.concatenate(chunks, axis=0).astype(np.float16)


def main():
    manifest_p = Path("data/manifest_include.csv")
    split_dir = Path("data/splits_include")
    in_cache = Path("cache_include")
    out_cache = Path("cache_continuous")
    out_splits = Path("data/splits_continuous")
    out_splits.mkdir(parents=True, exist_ok=True)
    for s in ["V", "H", "K"]:
        (out_cache / s).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_p)
    valid = df["clip_id"].astype(str).apply(lambda c: all((in_cache / s / f"{c}.npy").exists() for s in ["V", "H", "K"]))
    df = df[valid].reset_index(drop=True)

    split_map = {}
    for sp in ["train", "dev", "test"]:
        ids = set(json.load(open(split_dir / f"{sp}.json")))
        sub = df[df["clip_id"].isin(ids)]
        by_cls: Dict[str, List[str]] = {}
        for _, r in sub.iterrows():
            by_cls.setdefault(str(r["text"]), []).append(str(r["clip_id"]))
        split_map[sp] = by_cls

    # Conversational continuous multi-sign schemas (gloss tuple -> fluent English)
    schemas = [
        (["Hello", "How are you"], "Hello! How are you doing today?"),
        (["Good Morning", "How are you"], "Good morning! How are you?"),
        (["Good afternoon", "How are you"], "Good afternoon! How are you doing?"),
        (["Good evening", "I", "Pleased"], "Good evening! I am really pleased to see you."),
        (["Hello", "I", "Alright", "Thank you"], "Hello! I am doing alright, thank you."),
        (["Good Morning", "we", "Alright"], "Good morning! We are all doing alright."),
        (["we", "Pleased", "Summer"], "We are very pleased that the summer season is here."),
        (["I", "Winter", "Alright"], "I am doing alright despite the cold winter."),
        (["they", "Hello", "Thank you"], "They said hello, and we thanked them."),
        (["he", "Good Morning", "Alright"], "He wished us a good morning and said he is alright."),
        (["she", "Pleased", "Spring"], "She is very pleased with this lovely spring weather."),
        (["you", "Alright", "Thank you", "Good night"], "Glad you are alright. Thank you, and good night!"),
        (["Hello", "Good Morning", "I", "Pleased", "Summer"], "Hello and good morning! I am very pleased because summer has arrived."),
        (["Good evening", "How are you", "we", "Alright", "Thank you"], "Good evening! How are you? We are doing alright, thank you very much."),
        (["Monsoon", "we", "Pleased", "Thank you"], "We are pleased that the monsoon has finally arrived, thank you!"),
        (["Fall", "he", "Alright", "Good night"], "During fall he is doing alright. Good night!"),
    ]
    # Add dynamic Day/Time schemas if Days&Time clips are available
    all_train_cls = set(split_map["train"].keys())
    if {"Today", "Tomorrow", "Yesterday"}.issubset(all_train_cls):
        schemas.extend([
            (["Hello", "Today", "I", "Alright"], "Hello! Today I am doing alright."),
            (["Good Morning", "Today", "Summer"], "Good morning! Today feels like a bright summer day."),
            (["Yesterday", "Winter", "Today", "Spring"], "Yesterday felt like winter, and today feels like spring."),
            (["Tomorrow", "Morning", "we", "Pleased"], "Tomorrow morning we will be very pleased to meet you."),
            (["Today", "Monday", "I", "Alright", "Thank you"], "Today is Monday, and I am doing alright. Thank you!"),
            (["Tomorrow", "Friday", "they", "Pleased"], "Tomorrow is Friday, and they are really pleased."),
            (["Yesterday", "he", "Good evening", "Today", "Morning"], "Yesterday he greeted us in the evening, and again today this morning."),
            (["Good Morning", "Today", "Sunday", "we", "Summer", "Thank you"], "Good morning! Today is Sunday, and we are enjoying summer. Thank you!"),
        ])

    rng = random.Random(42)
    rows = []
    split_counts = {"train": 520, "dev": 75, "test": 110}
    split_ids_out = {"train": [], "dev": [], "test": []}

    for sp, target_n in split_counts.items():
        cls_dict = split_map[sp]
        usable = [(g_list, sent) for g_list, sent in schemas if all(g in cls_dict for g in g_list)]
        if not usable:
            continue
        for i in range(target_n):
            g_list, sent = usable[i % len(usable)]
            chosen_cids = [rng.choice(cls_dict[g]) for g in g_list]
            # Stitch V, H, K strictly using same-split clips -> 0.0% leakage!
            k_seqs = [np.load(in_cache / "K" / f"{cid}.npy") for cid in chosen_cids]
            v_seqs = [np.load(in_cache / "V" / f"{cid}.npy") for cid in chosen_cids]
            h_seqs = [np.load(in_cache / "H" / f"{cid}.npy") for cid in chosen_cids]

            cid_out = f"cont_{sp}_{i:04d}"
            np.save(out_cache / "K" / f"{cid_out}.npy", stitch_k_sequences(k_seqs, transition_frames=4))
            np.save(out_cache / "H" / f"{cid_out}.npy", stitch_generic_sequences(h_seqs, gap_frames=4))
            np.save(out_cache / "V" / f"{cid_out}.npy", stitch_generic_sequences(v_seqs, gap_frames=1))

            rows.append({
                "clip_id": cid_out,
                "text": sent,
                "glosses": " | ".join(g_list),
                "source_clips": ",".join(chosen_cids),
                "split": sp,
            })
            split_ids_out[sp].append(cid_out)

    pd.DataFrame(rows).to_csv("data/manifest_continuous.csv", index=False)
    for sp, ids in split_ids_out.items():
        with open(out_splits / f"{sp}.json", "w") as f:
            json.dump(ids, f, indent=2)
    print(f"[Continuous Corpus] Built {len(rows)} zero-leakage multi-sign sequences -> { {k: len(v) for k, v in split_ids_out.items()} }")


if __name__ == "__main__":
    main()

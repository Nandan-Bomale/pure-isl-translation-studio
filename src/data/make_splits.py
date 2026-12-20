import json
import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
import pandas as pd
import numpy as np


def create_grouped_splits(
    df: pd.DataFrame,
    group_col: str = "source_video",
    train_ratio: float = 0.8,
    dev_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
) -> Dict[str, List[str]]:
    """Partition clips into train, dev, test grouped by video/signer to prevent leakage.
    
    Args:
        df: DataFrame containing clip_id and group_col.
        group_col: Column to group by (e.g. source_video or signer_id).
        train_ratio: Fraction for training.
        dev_ratio: Fraction for dev.
        test_ratio: Fraction for test.
        seed: Random seed.
        
    Returns:
        Dict mapping split name ('train', 'dev', 'test') to list of clip_ids.
    """
    rng = np.random.RandomState(seed)
    
    if group_col not in df.columns or df[group_col].nunique() <= 1:
        # Fallback to clip_id if grouping column unavailable
        unique_groups = list(df["clip_id"].unique())
        group_to_clips = {c: [c] for c in unique_groups}
    else:
        unique_groups = list(df[group_col].unique())
        group_to_clips = df.groupby(group_col)["clip_id"].apply(list).to_dict()

    rng.shuffle(unique_groups)
    n = len(unique_groups)
    n_train = int(n * train_ratio)
    n_dev = int(n * dev_ratio)

    train_groups = set(unique_groups[:n_train])
    dev_groups = set(unique_groups[n_train:n_train + n_dev])
    test_groups = set(unique_groups[n_train + n_dev:])

    splits = {"train": [], "dev": [], "test": []}
    for g in train_groups:
        splits["train"].extend(group_to_clips[g])
    for g in dev_groups:
        splits["dev"].extend(group_to_clips[g])
    for g in test_groups:
        splits["test"].extend(group_to_clips[g])

    return splits


def check_leakage_and_overlap(
    df: pd.DataFrame,
    splits: Dict[str, List[str]]
) -> Dict[str, Any]:
    """Audit splits for exact sentence overlap and clip leakage."""
    id_to_text = dict(zip(df["clip_id"], df["text"].fillna("").astype(str).str.lower().str.strip()))
    
    train_sentences = set(id_to_text[cid] for cid in splits["train"])
    dev_sentences = set(id_to_text[cid] for cid in splits["dev"])
    test_sentences = set(id_to_text[cid] for cid in splits["test"])

    dev_overlap = dev_sentences.intersection(train_sentences)
    test_overlap = test_sentences.intersection(train_sentences)

    report = {
        "train_clips": len(splits["train"]),
        "dev_clips": len(splits["dev"]),
        "test_clips": len(splits["test"]),
        "train_unique_sentences": len(train_sentences),
        "dev_unique_sentences": len(dev_sentences),
        "test_unique_sentences": len(test_sentences),
        "dev_train_sentence_overlap_count": len(dev_overlap),
        "dev_train_sentence_overlap_pct": round(len(dev_overlap) / max(1, len(dev_sentences)) * 100, 2),
        "test_train_sentence_overlap_count": len(test_overlap),
        "test_train_sentence_overlap_pct": round(len(test_overlap) / max(1, len(test_sentences)) * 100, 2),
    }
    return report


def save_splits(splits: Dict[str, List[str]], out_dir: str) -> None:
    """Save split clip IDs to JSON files."""
    os.makedirs(out_dir, exist_ok=True)
    for split_name, clip_ids in splits.items():
        out_path = Path(out_dir) / f"{split_name}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(clip_ids, f, indent=2)
    print(f"Saved splits to {out_dir}")

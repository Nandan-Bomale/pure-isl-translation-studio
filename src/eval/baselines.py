import argparse
import collections
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from src.eval.metrics import compute_metrics


def eval_most_frequent_baseline(train_texts: List[str], eval_texts: List[str]) -> Dict[str, Any]:
    """Trivial Baseline 1: Predict the most frequent sentence from training data."""
    if len(train_texts) == 0:
        raise ValueError("Train texts cannot be empty")
    
    counter = collections.Counter(train_texts)
    most_common_text, count = counter.most_common(1)[0]
    hypotheses = [most_common_text] * len(eval_texts)

    metrics = compute_metrics(hypotheses, eval_texts)
    metrics["predicted_sentence"] = most_common_text
    metrics["train_frequency"] = count
    return metrics


def eval_pose_knn_baseline(
    train_clip_ids: List[str],
    train_texts: List[str],
    eval_clip_ids: List[str],
    eval_texts: List[str],
    cache_k_dir: str = "cache/K"
) -> Dict[str, Any]:
    """Trivial Baseline 2: 1-NN retrieval using mean skeletal keypoint vectors."""
    k_dir = Path(cache_k_dir)

    def load_mean_pose(clip_id: str) -> np.ndarray:
        p = k_dir / f"{clip_id}.npy"
        if not p.exists():
            return None
        arr = np.load(p, mmap_mode="r")
        return np.mean(arr, axis=0)

    # Filter to clips with available pose features
    train_vectors, valid_train_texts = [], []
    for cid, txt in zip(train_clip_ids, train_texts):
        v = load_mean_pose(cid)
        if v is not None:
            train_vectors.append(v)
            valid_train_texts.append(txt)

    eval_vectors, valid_eval_texts, valid_eval_ids = [], [], []
    for cid, txt in zip(eval_clip_ids, eval_texts):
        v = load_mean_pose(cid)
        if v is not None:
            eval_vectors.append(v)
            valid_eval_texts.append(txt)
            valid_eval_ids.append(cid)

    if len(train_vectors) == 0 or len(eval_vectors) == 0:
        return {"error": "Insufficient cached pose features for kNN baseline"}

    train_mat = np.stack(train_vectors, axis=0)
    eval_mat = np.stack(eval_vectors, axis=0)

    # Compute cosine similarities
    sims = cosine_similarity(eval_mat, train_mat)
    best_match_indices = np.argmax(sims, axis=1)
    hypotheses = [valid_train_texts[idx] for idx in best_match_indices]

    metrics = compute_metrics(hypotheses, valid_eval_texts)
    metrics["num_evaluated"] = len(hypotheses)
    return metrics


def run_baselines(manifest_path: str = "data/manifest.csv", split_dir: str = "data/splits", eval_split: str = "dev", out_dir: str = "report"):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(manifest_path)
    
    # Load splits if available
    train_split_f = Path(split_dir) / "train.json"
    eval_split_f = Path(split_dir) / f"{eval_split}.json"

    if train_split_f.exists() and eval_split_f.exists():
        with open(train_split_f, "r", encoding="utf-8") as f:
            train_ids = set(json.load(f))
        with open(eval_split_f, "r", encoding="utf-8") as f:
            eval_ids = set(json.load(f))
        
        train_df = df[df["clip_id"].isin(train_ids)]
        eval_df = df[df["clip_id"].isin(eval_ids)]
    else:
        # 80/20 fallback
        n_train = max(1, int(len(df) * 0.8))
        train_df = df.iloc[:n_train]
        eval_df = df.iloc[n_train:]

    if len(eval_df) == 0:
        eval_df = train_df

    train_texts = train_df["text"].fillna("").astype(str).tolist()
    eval_texts = eval_df["text"].fillna("").astype(str).tolist()
    train_clip_ids = train_df["clip_id"].astype(str).tolist()
    eval_clip_ids = eval_df["clip_id"].astype(str).tolist()

    print(f"\n================ Baseline Evaluations ({eval_split}) ================")
    print(f"Train samples: {len(train_df)} | {eval_split.capitalize()} samples: {len(eval_df)}")

    # 1. Most frequent sentence
    mf_metrics = eval_most_frequent_baseline(train_texts, eval_texts)
    print(f"\n[Baseline 0: Most Frequent Sentence]")
    print(f"  Predicted sentence: '{mf_metrics['predicted_sentence']}' (train freq: {mf_metrics['train_frequency']})")
    print(f"  BLEU-4: {mf_metrics['bleu_4']:.2f} | chrF: {mf_metrics['chrf']:.2f} | ROUGE-L: {mf_metrics['rouge_l']:.2f}")

    # 2. Pose kNN retrieval
    knn_metrics = eval_pose_knn_baseline(train_clip_ids, train_texts, eval_clip_ids, eval_texts)
    print(f"\n[Baseline 1: Pose 1-NN Retrieval]")
    if "error" in knn_metrics:
        print(f"  {knn_metrics['error']}")
    else:
        print(f"  BLEU-4: {knn_metrics['bleu_4']:.2f} | chrF: {knn_metrics['chrf']:.2f} | ROUGE-L: {knn_metrics['rouge_l']:.2f}")

    out_file = Path(out_dir) / f"baselines_{eval_split}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "most_frequent": mf_metrics,
            "pose_knn": knn_metrics
        }, f, indent=2)
    print(f"\nBaseline results saved to {out_file}\n======================================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="data/manifest.csv")
    parser.add_argument("--split-dir", type=str, default="data/splits")
    parser.add_argument("--split", type=str, default="dev", choices=["dev", "test"])
    parser.add_argument("--out", type=str, default="report")
    args = parser.parse_args()
    run_baselines(args.manifest, args.split_dir, args.split, args.out)

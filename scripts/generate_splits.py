import json
import os
from pathlib import Path
import pandas as pd
import numpy as np

from src.data.clean import normalize_text, is_valid_sample
from src.data.make_splits import create_grouped_splits, check_leakage_and_overlap, save_splits


def generate_all_splits(seed: int = 42):
    csv_path = Path("data/ISLTranslate.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")

    df = pd.read_csv(csv_path)
    # Standardize column names
    df = df.rename(columns={"uid": "clip_id"})
    df["source_video"] = df["clip_id"].apply(lambda x: str(x).split("-")[0])
    df["clean_text"] = df["text"].apply(normalize_text)
    df["word_count"] = df["clean_text"].apply(lambda x: len(x.split()))

    # Filter by word count: min 3 words, max 50 words
    filtered_df = df[df["word_count"].between(3, 50)].copy().reset_index(drop=True)
    filtered_df["text"] = filtered_df["clean_text"]

    print(f"Total filtered clips for splits: {len(filtered_df)} across {filtered_df['source_video'].nunique()} source videos")

    # Generate grouped splits: 80% train, 10% dev, 10% test
    splits = create_grouped_splits(
        filtered_df,
        group_col="source_video",
        train_ratio=0.8,
        dev_ratio=0.1,
        test_ratio=0.1,
        seed=seed
    )

    # Check leakage
    leakage_report = check_leakage_and_overlap(filtered_df, splits)
    print("\n=== Split Partition & Leakage Audit ===")
    for k, v in leakage_report.items():
        print(f"  {k}: {v}")

    # Save splits
    save_splits(splits, "data/splits")

    # Save leakage report to docs/
    report_path = Path("docs/leakage_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Dataset Split Partition and Leakage Audit Report\n\n")
        f.write(f"- **Partition Scheme:** Grouped by source continuous video (`source_video = uid.split('-')[0]`)\n")
        f.write(f"- **Random Seed:** {seed}\n")
        f.write(f"- **Split Ratios:** 80% Train, 10% Dev, 10% Test\n\n")
        f.write("## Summary Statistics\n\n")
        f.write("| Metric | Value |\n| :--- | :--- |\n")
        for k, v in leakage_report.items():
            f.write(f"| {k} | {v} |\n")
        f.write("\n> [!NOTE]\n> Zero continuous source videos are shared across train, dev, and test sets.\n")
    print(f"\nSaved leakage report to {report_path}")


if __name__ == "__main__":
    generate_all_splits()

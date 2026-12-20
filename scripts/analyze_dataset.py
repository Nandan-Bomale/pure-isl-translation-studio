import pandas as pd
import numpy as np
from src.data.clean import normalize_text


def analyze():
    df = pd.read_csv("data/ISLTranslate.csv")
    print("=== ISLTranslate Dataset Statistical Profile ===")
    print(f"Total raw clips: {len(df)}")

    # Extract source video
    df["source_video"] = df["uid"].apply(lambda x: str(x).split("-")[0])
    num_sources = df["source_video"].nunique()
    print(f"Unique source continuous videos: {num_sources}")
    print(f"Average clips per source video: {len(df) / num_sources:.1f}")

    # Text cleaning
    df["clean_text"] = df["text"].apply(normalize_text)
    df["word_count"] = df["clean_text"].apply(lambda x: len(x.split()))

    print(f"Unique raw sentences: {df['text'].nunique()}")
    print(f"Unique normalized sentences: {df['clean_text'].nunique()}")

    all_words = set(w for s in df["clean_text"] for w in s.lower().split())
    print(f"Total vocabulary size: {len(all_words)} unique words")

    print("\nSentence Length (words) Distribution:")
    stats = df["word_count"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    print(stats.to_string())

    # Filtering analysis
    valid = df[df["word_count"].between(3, 50)]
    print(f"\nClips meeting quality criteria (3 <= words <= 50): {len(valid)} / {len(df)} ({len(valid)/len(df)*100:.1f}%)")

    # Sample sentences
    print("\nSample pairs (raw vs cleaned):")
    sample = df.sample(5, random_state=42)
    for idx, row in sample.iterrows():
        print(f"  [{row['uid']}] Raw: {row['text']}")
        print(f"     Clean: {row['clean_text']} ({row['word_count']} words)\n")


if __name__ == "__main__":
    analyze()

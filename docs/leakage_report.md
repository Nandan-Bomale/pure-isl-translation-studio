# Dataset Split Partition and Leakage Audit Report

- **Partition Scheme:** Grouped by source continuous video (`source_video = uid.split('-')[0]`)
- **Random Seed:** 42
- **Split Ratios:** 80% Train, 10% Dev, 10% Test

## Summary Statistics

| Metric | Value |
| :--- | :--- |
| train_clips | 19219 |
| dev_clips | 2346 |
| test_clips | 2443 |
| train_unique_sentences | 18653 |
| dev_unique_sentences | 2322 |
| test_unique_sentences | 2414 |
| dev_train_sentence_overlap_count | 224 |
| dev_train_sentence_overlap_pct | 9.65 |
| test_train_sentence_overlap_count | 162 |
| test_train_sentence_overlap_pct | 6.71 |

> [!NOTE]
> Zero continuous source videos are shared across train, dev, and test sets.

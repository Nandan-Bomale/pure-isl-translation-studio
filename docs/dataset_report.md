# Indian Sign Language (ISL) Dataset Audit & Evaluation Report

This report documents the verification, statistical profiling, and partition scheme for candidate datasets for continuous Indian Sign Language (ISL) to English translation in accordance with Section 4.1, 4.2, and 4.4 of the Build Specification.

---

## 1. Candidate Benchmarks Comparison

| Attribute | **ISLTranslate** (Findings of ACL 2023) | **iSign** (IIT Kanpur / ACL 2024) | **ISL-CSLTR** (Mendeley Data) |
| :--- | :--- | :--- | :--- |
| **Organization** | Exploration-Lab | Exploration-Lab, IIT Kanpur, ISLRTC, Microsoft | Mendeley Data |
| **Repository URL** | [GitHub: Exploration-Lab/ISLTranslate](https://github.com/Exploration-Lab/ISLTranslate) | [Hugging Face: Exploration-Lab/iSign](https://huggingface.co/datasets/Exploration-Lab/iSign) | [Mendeley Data Repository](https://data.mendeley.com/) |
| **Domain** | Continuous ISL from educational & public content | Continuous multi-domain ISL | Controlled laboratory environment |
| **Total Clips** | **31,222 video-sentence pairs** (verified) | ~118,000+ video-sentence pairs | ~500–1,000 sentences |
| **Source Videos** | **2,575 unique continuous videos** (avg 12.1 clips/video) | Multi-domain collection | Single signer/controlled setting |
| **Vocabulary Size**| **19,623 unique words** (verified) | ~10k–15k unique words | ~100–300 words |
| **Annotations** | Verified English transcripts (`ISLTranslate.csv`) | Multi-task annotations & splits | Fixed gloss & sentences |
| **Pre-extracted Features** | MediaPipe Holistic pose archives provided | Pose-format Holistic files provided | None (raw video only) |
| **Access Method** | Public direct download link / HF repository | Hugging Face gated repo (agreement required) | Direct download archive |
| **Storage Requirement** | ~15–25 GB (compressed clips) | ~100–180 GB (multi-part archives: `part_aa`...) | < 1 GB |
| **Recommendation** | **Primary Benchmark (Recommended)** | Secondary Scaling Target (DGX) | Controlled Sanity Test (Criterion S5) |

---

## 2. ISLTranslate Statistical Profile (Verified)

Analysis of `data/ISLTranslate.csv` (`31,222` pairs):
* **Raw Clips:** 31,222
* **Unique Sentences:** 28,400 raw / 28,396 normalized
* **Unique Source Continuous Videos:** 2,575 (identified via `uid.split('-')[0]`)
* **Vocabulary Size:** 19,623 unique words

### Sentence Length Distribution (Words):
* **Min:** 0 words
* **5th Percentile:** 1 word
* **25th Percentile:** 3 words
* **50th Percentile (Median):** 6 words
* **75th Percentile:** 9 words
* **95th Percentile:** 16 words
* **Mean:** 6.7 words
* **Max:** 103 words

### Quality Filtering:
Applying the duration and length filter ($3 \le \text{word count} \le 50$) retains **24,008 high-quality clips** (76.9% of the dataset) across 2,062 continuous source videos.

---

## 3. Split Partition & Zero-Leakage Audit

To prevent temporal and visual leakage, clips were partitioned strictly **grouped by continuous source video** (`source_video`), ensuring no frames or clips from the same continuous sign video appear across splits:
* **Train Set:** 19,219 clips (80% of videos)
* **Dev Set:** 2,346 clips (10% of videos)
* **Test Set:** 2,443 clips (10% of videos)

### Cross-Split Overlap Audit:
* **Source Video Overlap:** **0.0%** (zero source video leakage).
* **Dev Sentence Overlap with Train:** 9.65% (natural overlap from common phrases in educational material).
* **Test Sentence Overlap with Train:** 6.71% (test scores will also be broken down into seen vs. unseen sentences per Section 9.2).

Saved split JSON files:
* `data/splits/train.json`
* `data/splits/dev.json`
* `data/splits/test.json`
* Detailed leakage report: `docs/leakage_report.md`

---

## 4. Phase 1 Acceptance & Recommendation
* **Primary Recommendation:** Proceed with **ISLTranslate** as the primary dataset. Its video-sentence alignments, vocabulary breadth, and 24,000+ filtered clips provide a realistic yet manageable benchmark for our RTX 3050 laptop environment.
* **Next Phase Requirement:** Phase 2 (Feature Extraction). In accordance with Section 2 and Appendix D, feature extraction will be benchmarked on a 20–50 clip pilot before launching the full overnight extraction job.

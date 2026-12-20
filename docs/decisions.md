# Project Decisions & Verification Log

This document tracks all architectural choices, verification of build spec assumptions, and deviations from the initial plan.

---

## 1. Environment & Hardware Verification
* **Local Machine GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM).
* **Driver & CUDA:** Driver version 610.88 with CUDA 13.3 driver support.
* **Compute Capabilities:** Ampere architecture (sm_86). Supports native `bfloat16` (`bf16`) and `float16` (`fp16`).
* **Python Environment:** Python 3.11.9. Created isolated virtual environment `.venv` at project root (`c:\DL Project\.venv`).
* **PyTorch Version Selected:** PyTorch 2.6.0 with CUDA 12.4 (`cu124`), perfectly matching Ampere architecture and NVIDIA driver capabilities.

---

## 2. Dataset Verification (iSign vs. ISLTranslate)
* **ISLTranslate:**
  * **Repository:** `Exploration-Lab/ISLTranslate` (ACL paper)
  * **Size:** ~31,000+ continuous ISL-to-English pairs.
  * **Format:** Video UIDs, English text mapping (`ISLTranslate.csv`), raw video clips, and pre-extracted MediaPipe Holistic pose files.
  * **Suitability:** Highly suitable as primary local dataset; avoids YouTube link decay because clips and poses are mirrored directly.
* **iSign:**
  * **Repository:** `Exploration-Lab/iSign` on Hugging Face Datasets (IIT Kanpur, ISLRTC, Microsoft).
  * **Size:** 118,000+ pairs (largest continuous benchmark).
  * **Format:** Gated dataset requiring user agreement acceptance on Hugging Face; raw video files are multi-gigabyte split archive parts (`part_aa`, `part_ab`).
  * **Suitability:** Recommended for scaling and DGX evaluation once the primary pipeline passes acceptance on ISLTranslate.

---

## 3. Architecture & Model IDs
* **Stream V:** `MCG-NJU/videomae-base-finetuned-kinetics` (VideoMAE-base).
* **Stream H:** `facebook/dinov2-small` (384-d per crop).
* **Stream K:** MediaPipe Holistic (42 hand landmarks, 13 upper-body pose landmarks, 40 face contour landmarks).
* **Seq2Seq Decoder:** `google/flan-t5-base` with PEFT LoRA (rank 16, alpha 32 on attention projections).
* **Pretraining Alignment (Stage A):** `sentence-transformers/all-MiniLM-L6-v2`.


---

## 4. Phase 0 Acceptance Test Execution
* **Date:** 2026-11-24
* **Hardware Verified:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)
* **Test 1:** VideoMAE-base forward pass in `fp16` on GPU: Passed (output shape: `[2, 1568, 768]`).
* **Test 2:** T5 Seq2Seq decoder forward pass with input embeddings in `fp16`: Passed (loss: 10.875).
* **Peak VRAM Allocated:** 258.2 MB / 4096 MB.
* **Test Suite:** 9 unit tests in `tests/` collected and passed.

---

## 5. Grouped Split Partition Strategy
* Grouped by `source_video` extracted from `uid.split('-')[0]`.
* Total clips filtered: 24,008 across 2,062 continuous videos.
* Train: 19,219 clips | Dev: 2,346 clips | Test: 2,443 clips.
* Source video cross-split leakage: Exactly 0.0%.
* Overlap: Dev sentence overlap with train is 9.65%; test sentence overlap is 6.71%.

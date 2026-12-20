# Pure-ISL Neural Translation Studio -- Simple Project Guide

A quick, easy-to-read guide explaining what our project builds, the system architecture, models, datasets, tech stack, and team roles for presenting to Sir.

---

## 1. What Are We Building?

We built a **Pure Indian Sign Language (ISL) AI web application** that translates continuous ISL videos and live webcam signing into **English sentences**, plus **Hindi (`hi`) and Kannada (`kn`) translations with spoken audio (TTS)** and real-time skeleton tracking.

- **Pure ISL Scope:** Trained strictly on full-duration HD Indian Sign Language datasets (`NO` ASL mode, `NO` truncated 1-second JPEG clips).
- **Input:** Any uploaded/sample HD `.mp4` ISL video OR live browser webcam stream (`WebSocket`).
- **Output:** English sentence + Hindi & Kannada translations + speech output + body/hand/face skeleton overlay.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["HD Video Upload or Live Webcam"] --> B["Whole-Body Pose Extraction (rtmlib COCO-133 / MediaPipe)"]
    B --> C["Pure-ISL Sign Models (Uni-Sign ST-GCN + Sign Spotter)"]
    C --> D["English Sentence Decoding (mT5-base LoRA / Flan-T5)"]
    D --> E["Indic Translation (Hindi & Kannada)"]
    E --> F["FastAPI Web Studio + Skeleton HUD + TTS"]
```

**Step-by-step flow:**
1. **Capture Video:** Live webcam stream (`448px` frames over `/ws/live` with non-blocking background workers) or uploaded/gallery HD `.mp4` video.
2. **Extract Skeleton Keypoints:** Uses **body, hand, and facial landmarks** instead of raw background pixels for robustness to lighting and clothing.
3. **Translate Pure-ISL to English:**
   - **Continuous HD sentences** run through **Uni-Sign (`COCO-133 ST-GCN + mT5-base LoRA`)** fine-tuned purely on Indian Sign Language corpora.
   - **Fast live isolated signs** use **Sliding-Window Sign Spotter / SignActionClassifier** (`Conv1d + BiGRU + Temporal Transformer`) + **Flan-T5** for natural English realization.
   - **Dual-signer wide videos** split left/right signer crops for turn-by-turn dialogue translation.
4. **Translate to Hindi & Kannada + Speak:** Post-hoc neural translators convert English output into Hindi and Kannada with browser Web Speech TTS.

---

## 3. Models Used

| Model | Architecture | Role in Our Project |
| :--- | :--- | :--- |
| **rtmlib Wholebody** (`YOLOX-tiny` + `RTMW-L`) | ONNX pose estimator (`133` COCO keypoints) | Extracts body, hand, and face coordinates for continuous HD ISL videos. |
| **MediaPipe HolisticLandmarker** | Real-time pose, hand & face tracker (`VIDEO` mode) | Powers smooth ~20–24 FPS live browser skeleton HUD and fast sign features. |
| **Uni-Sign + mT5-base (PEFT LoRA)** | `ST-GCN` + `google/mt5-base` seq2seq (`r=32, alpha=64`) | Primary **continuous Pure-ISL sentence-to-English translator**. |
| **SignActionClassifier / SlidingWindowSignSpotter** | `Conv1d + BiGRU + Temporal Transformer` (+ `VideoMAE-base` & `DINOv2-small` streams) | Fast live isolated ISL sign recognition (`44` classes) and multi-sign burst spotting. |
| **ConversationRealizer (`Flan-T5-base`)** | `google/flan-t5-base` Seq2Seq LM | Converts spotted word glosses into natural English sentences. |
| **IndicTranslator (HI & KN)** | `MarianMT` (`opus-mt-en-hi`) + `NLLB-200` (`nllb-200-distilled-600M`) | Translates English output into **Hindi** and **Kannada**. |

---

## 4. Pure-ISL Datasets Used

- **ISL-HD Video Sentences (`biswajit002`):** `754` full-duration `1080×1920` `24 FPS` `.mp4` videos across `15` everyday sentences (strict timestamp-ordered 80/10/10 split).
- **ISL-CSLTR Full Videos (`Videos_Sentence_Level`):** `655` full-duration `25 FPS` `.mp4` videos across `97+` sentences (HD-preferred zero-leakage holdout; replaced old 1-second JPEG frame folders).
- **ISLVT:** `147` unique `1920×1080` `25 FPS` continuous everyday sentence `.mp4` videos (unseen take-2 holdout).
- **INCLUDE Extended (`44` classes):** Isolated ISL words powering fast live webcam sign recognition and multi-sign spotting.

*(All train/dev/test splits enforce zero shared video files between splits.)*

---

## 5. Tech Stack

- **Deep Learning & NLP:** Python, PyTorch (Kaggle GPU training + local RTX 3050 inference), HuggingFace `transformers`, `peft` (LoRA)
- **Vision & Tracking:** `mediapipe`, `rtmlib` (`onnxruntime`), OpenCV (`cv2`), FFmpeg (`H.264`)
- **Backend API & Live Stream:** `FastAPI`, `Uvicorn`, `WebSockets` (`scripts/web_app.py`)
- **Frontend UI:** HTML, CSS, Vanilla JS SPA (`src/web/index.html`), DPR-scaled Canvas skeleton HUD, Web Speech API (TTS)
- **Verification:** `pytest`, `node --check`, blind API audit (`scripts/curate_verified_hd_gallery.py`), WebSocket benchmark (`scripts/verify_live_ws.py`)

---

## 6. Team Roles (4-Person Presentation Split)

1. **Person 1 -- Problem, Pure-ISL Datasets & Pose Tracking:** Explains why we dropped 1-second JPEGs & ASL, describes the 3 HD `.mp4` sentence datasets + `INCLUDE-44`, zero-leakage splits, and why skeleton tracking (`rtmlib` + `MediaPipe`) beats raw-pixel backgrounds.
2. **Person 2 -- Continuous & Fast Sign Models:** Explains **Uni-Sign (`ST-GCN + mT5-base` LoRA)** two-stage Pure-ISL training, **Sign Spotter (`BiGRU + Transformer`)**, and confidence gating.
3. **Person 3 -- Sentence Realization & Indic Translation:** Explains **Flan-T5** gloss realization, **MarianMT (`HI`) + NLLB-200 (`KN`)**, and speech output.
4. **Person 4 -- Web Studio & Live Demo (`http://127.0.0.1:7860`):** Demonstrates Live Camera (`Fast ISL Signs` + `Continuous ISL Sentence`, mirror fix, EMA skeleton HUD) and the Continuous Video Lab (blind upload or `69` verified unseen HD `.mp4` clips across all 3 datasets).

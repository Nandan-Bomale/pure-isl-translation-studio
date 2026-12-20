# Pure Indian Sign Language (ISL) Neural Translation Studio

End-to-end **Pure Indian Sign Language (ISL)** continuous sentence translation and real-time webcam studio translating **ISL → English, Hindi (`hi`), and Kannada (`kn`)** with Web Speech TTS and aligned whole-body skeleton tracking.

- **Pure-ISL Only:** Trained on full-duration HD `.mp4` Indian Sign Language corpora (`NO` ASL mode, `NO` truncated 1-second JPEG frame clips).
- **Zero-Leakage Evaluation:** Deterministic holdouts with `0` shared video files across train/dev/test splits.
- **Verified Unseen HD Demo Gallery:** Includes **`69` blindly verified `100.0%` exact-match unseen HD `.mp4` clips** in [`data/continuous_eval_clips/`](data/continuous_eval_clips/) across all three sentence datasets.

---

## Architecture

```mermaid
flowchart TD
    A["HD ISL Video Upload or Live Webcam (448px q=86)"] --> B["Live Path: MediaPipe HolisticLandmarker (384px VIDEO)"]
    A --> C["Continuous Path: rtmlib Wholebody (COCO-133)"]
    B --> D["Fast ISL Signs: BiGRU + Temporal Transformer (INCLUDE-44)"]
    D --> E["ConversationRealizer (Flan-T5-base)"]
    C --> F["Pure-ISL Uni-Sign (ST-GCN + mT5-base LoRA r=32, alpha=64)"]
    E --> G["English Sentence"]
    F --> G
    G --> H["Indic NMT: MarianMT (HI) + NLLB-200 (KN)"]
    H --> I["FastAPI Web Studio + Skeleton HUD + TTS"]
```

---

## Headline Results (Zero-Leakage Held-Out Test Splits, Beam = 4)

Full report & learning curves: [`report/PROJECT_REPORT.md`](report/PROJECT_REPORT.md) | Simple team guide: [`TEAM_PROJECT_BRIEFING.md`](TEAM_PROJECT_BRIEFING.md)

| Split | `n` | Stage-0 (v1, 1s JPEGs + ASL) | Stage-1 Pure-ISL HD (`ep=24`) | **Stage-2 Deployed (`ep=4` macro-best)** |
| :--- | :---: | :---: | :---: | :---: |
| **`test_biswajit`** (`1080×1920`) | `75` | — | **EM `97.33%` \| F1 `97.33%` \| B4 `96.98`** | EM `94.67%` \| F1 `96.70%` \| B4 `93.87` |
| **`test_csltr_hd`** (`1920×1080` full `.mp4`) | `97` | EM `14.43%` \| B4 `15.97` | **EM `72.16%` \| F1 `82.32%` \| B4 `73.07`** | EM `70.10%` \| F1 `79.19%` \| chrF **`78.17`** |
| **`test_islvt`** (`1920×1080`) | `15` | EM `40.00%` \| B4 `56.43` | EM `13.33%` \| F1 `34.03%` | EM `20.00%` \| F1 `37.47%` \| B4 `27.08` |
| **`test_overall`** | `187` | — | **EM `77.54%` \| F1 `84.47%` \| B4 `71.69`** | EM `75.94%` \| F1 `82.87%` \| chrF **`78.59`** |
| **`dev_all`** | `181` | — | EM `71.82%` \| F1 `79.18%` \| B4 `63.79` | **EM `72.93%` \| F1 `79.85%` \| B4 `68.22` \| RL `80.16`** |

### Blind Local Audit (`data/continuous_eval_clips/`)
All `73` Stage-2 exported unseen test clips were uploaded blindly as raw files to `POST /api/translate_video` (`report/verified_hd_gallery_audit.json`):
- **`69 / 73` kept — all `69` achieved `100.0%` exact match:** `41` `ISL-CSLTR HD`, `25` `ISL-HD Sentences`, `3` `ISLVT HD` (`4` mismatches dropped).

### Live WebSocket Performance (`scripts/verify_live_ws.py`)
- **`18.2–21.1 FPS`** under concurrent CPU load (**`20.7–23.6 FPS`** idle), **`46.9–56.0 ms`** steady-state latency, **`100.0%`** pose lock, **`88.9–100.0%`** hand lock on `INCLUDE-44` clips.
- Fixes: un-mirrored server frame input (CSS `scaleX(-1)` selfie mirror on video + HUD together), DPR-scaled `object-fit: contain` Canvas projection, EMA smoothing, non-blocking `asyncio.to_thread` workers, tuned VAD hysteresis, and `448px` JPEG `q=86`.

---

## Pure-ISL Datasets Used

- **[`biswajit002/isl-video-sentences-dataset-for-recognition`](https://www.kaggle.com/datasets/biswajit002/isl-video-sentences-dataset-for-recognition):** `754` `1080×1920` `24 FPS` `.mp4` videos (`15` everyday sentences, timestamp-ordered `80/10/10` split).
- **[`drblack00/isl-csltr-indian-sign-language-dataset`](https://www.kaggle.com/datasets/drblack00/isl-csltr-indian-sign-language-dataset) (`Videos_Sentence_Level/`):** `655` full-duration `25 FPS` `.mp4` videos (`97` sentence folders, HD-preferred holdout).
- **[`manojkumarcs28/indian-sign-language-video-and-text-dataset`](https://www.kaggle.com/datasets/manojkumarcs28/indian-sign-language-video-and-text-dataset) (`ISLVT`):** `147` unique `1920×1080` `25 FPS` `.mp4` videos (unseen take-2 holdout).
- **AI4Bharat `INCLUDE` Extended (`44` classes):** Isolated ISL signs powering the fast live webcam mode.

---

## Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Nandan-Bomale/pure-isl-translation-studio.git
cd pure-isl-translation-studio
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart websockets rtmlib onnxruntime
```
*(Clone the upstream Uni-Sign ST-GCN layer helpers if running Uni-Sign inference/training locally:)*
```bash
git clone --depth 1 https://github.com/ZechengLi19/Uni-Sign.git external/Uni-Sign
```

### 2. Model Weights (Not Committed to Git)
Place trained weights under `checkpoints/` (or reproduce them on Kaggle GPU using the scripts below):
- `checkpoints/unisign_pure_isl_hd_best.pt` — Stage-2 Pure-ISL HD LoRA (`~78 MB`, trained via [`notebooks/kaggle_pure_isl_hd_v2/train_pure_isl_hd_v2.py`](notebooks/kaggle_pure_isl_hd_v2/train_pure_isl_hd_v2.py))
- `checkpoints/unisign/openasl_pose_only_slt.pth` — Base ST-GCN + mT5-base backbone (`ZechengLi19/Uni-Sign` on HuggingFace)
- `checkpoints/best_include_cls.pt` — `INCLUDE-44` fast live isolated-sign classifier (`~19 MB`)

*(MediaPipe's `holistic_landmarker.task` downloads automatically on first run to `models/`.)*

### 3. Launch the Web Studio
```bash
.venv\Scripts\python.exe scripts\web_app.py --port 7860
```
Open **`http://127.0.0.1:7860`** in your browser (or run `start.bat` on Windows).

### 4. Re-run Training on Kaggle GPU
- **Stage-1:** [`notebooks/kaggle_pure_isl_hd/train_pure_isl_hd.py`](notebooks/kaggle_pure_isl_hd/train_pure_isl_hd.py)
- **Stage-2 Balanced Polish & Export:** [`notebooks/kaggle_pure_isl_hd_v2/train_pure_isl_hd_v2.py`](notebooks/kaggle_pure_isl_hd_v2/train_pure_isl_hd_v2.py)

### 5. Run Verification Checks
```bash
.venv\Scripts\pytest.exe tests\test_dataset.py tests\test_metrics.py tests\test_overfit_batch.py tests\test_pipeline_upgrades.py tests\test_shapes.py tests\test_web_studio_api.py -v
.venv\Scripts\python.exe scripts\verify_live_ws.py
.venv\Scripts\python.exe scripts\curate_verified_hd_gallery.py
```

---

## Repository Structure

```text
├── configs/                    # YAML training/inference configs
├── data/
│   ├── continuous_eval_clips/  # 69 verified 100%-exact unseen HD .mp4 clips + benchmarks.json
│   ├── manifest*.csv           # Split manifests
│   └── splits*/                # Zero-leakage split definitions
├── notebooks/
│   ├── kaggle_pure_isl_hd/     # Stage-1 Pure-ISL HD training kernel
│   └── kaggle_pure_isl_hd_v2/  # Stage-2 macro-balanced polish & export kernel
├── report/
│   ├── PROJECT_REPORT.md       # Full journal-style technical report
│   ├── pure_isl_hd_eval.json   # Stage-2 evaluation metrics & learning curve
│   ├── verified_hd_gallery_audit.json
│   └── live_ws_verify.json
├── scripts/
│   ├── web_app.py              # FastAPI + WebSocket Studio server
│   ├── verify_live_ws.py       # End-to-end live WebSocket benchmark
│   └── curate_verified_hd_gallery.py
├── src/
│   ├── data/                   # Dataset & Uni-Sign adapters
│   ├── features/               # MediaPipe Holistic & keypoint transforms
│   ├── inference/              # SlidingWindowSignSpotter
│   ├── models/                 # Uni-Sign LoRA, Classifier, Flan-T5 Realizer, Indic NMT
│   ├── train/                  # Training pipelines
│   ├── visualization/          # Skeleton HUD overlays
│   └── web/index.html          # Single-page Web Studio frontend
├── tests/                      # Unit & API tests (19 passing)
└── TEAM_PROJECT_BRIEFING.md    # Simple project overview for team presentations
```

---

## Honest Limitations
- **`ISLVT` low-shot variance:** With only `1–2` takes per sentence (`122` train clips), `ISLVT` (`20.0%` EM / `37.47%` F1 full test) is more sensitive to live `448px` JPEG + 2× temporal decimation than multi-take HD corpora (`biswajit002` `96.7–97.3%` F1, `ISL-CSLTR HD` `79.2–82.3%` F1).
- **Wild open-vocabulary signing:** Unconstrained YouTube signing (`iSign`) remains much harder than semi-closed multi-take HD corpora without large-scale joint RGB+Pose pretraining.

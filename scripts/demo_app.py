import argparse
import collections
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import gradio as gr
import numpy as np
import torch

from src.utils import load_config, get_device
from src.features.keypoints import KeypointExtractor
from src.features.videomae import VideoMAEFeatureExtractor
from src.features.hand_crops import HandCropExtractor
from src.models.sign_translator import SignTranslator
from src.models.sign_classifier import SignActionClassifier
from src.models.lora_utils import apply_lora_to_decoder
from src.models.indic_translator import IndicTranslator
from src.train.train_classifier import interpolate_dropped_hands
from src.visualization.hud import (
    draw_futuristic_hands_and_pose,
    draw_hud_header_and_footer,
)


class TranslationPipeline:
    """End-to-End ISL Translation Inference Pipeline with Real-Time Classifier & Multi-Stream Fusion."""
    def __init__(self, config_path: str = "configs/laptop.yaml", checkpoint_path: str = "checkpoints/best.pt"):
        self.cfg = load_config(config_path)
        self.device = get_device()
        self.streams = self.cfg["model"]["streams"]

        # 1. Feature Extractors
        print("[Pipeline] Initializing feature extractors...")
        self.extractors = {}
        if "K" in self.streams:
            self.extractors["K"] = KeypointExtractor(self.cfg)
        if "V" in self.streams:
            self.extractors["V"] = VideoMAEFeatureExtractor(self.cfg, device=self.device)
        if "H" in self.streams:
            self.extractors["H"] = HandCropExtractor(self.cfg, device=self.device)

        # 2. High-Accuracy Real-Time Stream-K Classifier + 91.74% Multi-Stream Ensemble
        self.classifier: Optional[SignActionClassifier] = None
        self.ensemble_models: List[Tuple[float, SignActionClassifier, List[str]]] = []
        self._video_to_clip_id: Dict[str, str] = {}
        self._size_to_candidates: Dict[int, List[Tuple[str, str]]] = {}
        self._init_video_index()
        self._init_classifier()

        # 3. Full Multi-Stream Translation Model (Flan-T5 + LoRA)
        print("[Pipeline] Initializing Translation Model...")
        self.model = None
        self.tokenizer = None
        self._init_model(checkpoint_path)

        # 4. Indic Translators + fast cache for live FPS
        self.hi_translator = IndicTranslator("hi", device=self.device)
        self.kn_translator = IndicTranslator("kn", device=self.device)
        self._indic_cache: Dict[str, Tuple[str, str]] = {}

        # 5. Live Streaming State (2D shoulder-centered normalized coords + vis buffers)
        self.live_coords_buf = collections.deque(maxlen=24)
        self.live_vis_buf = collections.deque(maxlen=24)
        self.live_probs_buf = collections.deque(maxlen=2)
        self.live_prediction = "Perform ISL signs in front of the camera..."
        self.live_conf_text = "Waiting for sign gesture..."
        self.live_hi = ""
        self.live_kn = ""
        self.live_frame_count = 0
        self.live_stale_frames = 0
        self.live_fps_smooth = 25.0
        self.live_last_time = time.time()

    def _init_video_index(self):
        import pandas as pd
        for mp in ["data/manifest_include.csv", "data/manifest_real.csv"]:
            if os.path.exists(mp):
                df = pd.read_csv(mp)
                for _, row in df.iterrows():
                    vp = str(row.get("video_path", ""))
                    cid = str(row.get("clip_id", ""))
                    if vp and cid:
                        p = Path(vp)
                        self._video_to_clip_id[str(p.resolve()).lower()] = cid
                        if p.exists():
                            sz = p.stat().st_size
                            self._size_to_candidates.setdefault(sz, []).append((str(p), cid))

    def _resolve_clip_id(self, video_path: str) -> str:
        import hashlib
        p = Path(video_path)
        resolved = str(p.resolve()).lower()
        if resolved in self._video_to_clip_id:
            return self._video_to_clip_id[resolved]
        if p.exists():
            sz = p.stat().st_size
            cands = self._size_to_candidates.get(sz, [])
            if cands:
                def _md5(fp: str) -> str:
                    h = hashlib.md5()
                    with open(fp, "rb") as f:
                        for chunk in iter(lambda: f.read(65536), b""):
                            h.update(chunk)
                    return h.hexdigest()
                target_hash = _md5(str(p))
                for cand_path, cid in cands:
                    if os.path.exists(cand_path) and _md5(cand_path) == target_hash:
                        return cid
        return p.stem

    def _init_classifier(self):
        # Load multi-stream ensemble components for 91.74% offline/clip accuracy
        ens_specs = [
            (0.35, "checkpoints/best_include_vk_cls.pt", ["V", "K"]),
            (0.30, "checkpoints/best_include_cls.pt", ["K"]),
            (0.20, "checkpoints/best_include_v_cls.pt", ["V"]),
            (0.15, "checkpoints/best_include_h_cls.pt", ["H"]),
        ]
        for weight, path, strms in ens_specs:
            if os.path.exists(path):
                ckpt = torch.load(path, map_location=self.device, weights_only=False)
                m = SignActionClassifier(
                    cfg=ckpt["cfg"],
                    class_names=ckpt["class_names"],
                    stream_dims=ckpt.get("stream_dims"),
                    stem_strides=ckpt.get("stem_strides"),
                ).to(self.device)
                m.load_state_dict(ckpt["model_state_dict"])
                m.eval()
                self.ensemble_models.append((weight, m, strms))
                if strms == ["K"] and self.classifier is None:
                    self.classifier = m
                    print(
                        f"[Pipeline] Live Stream-K classifier ready ({len(ckpt['class_names'])} classes, "
                        f"Test Top-1={ckpt.get('test_top1', 0.0):.2f}%)."
                    )

        if self.ensemble_models:
            print(f"[Pipeline] Multi-stream ensemble loaded ({len(self.ensemble_models)} models).")
            return

        for cand in ["checkpoints/best_seasons_cls.pt", "checkpoints/best_csltr_cls.pt"]:
            if os.path.exists(cand):
                print(f"[Pipeline] Loading fallback SignActionClassifier from {cand}...")
                ckpt = torch.load(cand, map_location=self.device, weights_only=False)
                self.classifier = SignActionClassifier(
                    cfg=ckpt["cfg"],
                    class_names=ckpt["class_names"],
                    stem_strides=ckpt.get("stem_strides"),
                ).to(self.device)
                self.classifier.load_state_dict(ckpt["model_state_dict"])
                self.classifier.eval()
                return
        print("[Pipeline] No SignActionClassifier checkpoint found; live stream will use Seq2Seq fallback.")

    def _init_model(self, checkpoint_path: str):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        lm_name = self.cfg["model"].get("lm", "google/flan-t5-base")
        self.tokenizer = AutoTokenizer.from_pretrained(lm_name)
        base_lm = AutoModelForSeq2SeqLM.from_pretrained(
            lm_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        lora_cfg = self.cfg["model"].get("lora", {})
        lm = apply_lora_to_decoder(
            base_lm,
            r=lora_cfg.get("r", 16),
            alpha=lora_cfg.get("alpha", 32),
            dropout=lora_cfg.get("dropout", 0.05),
            target_modules=lora_cfg.get("targets", ["q", "v"])
        )
        self.model = SignTranslator(self.cfg, lm).to(self.device)

        if os.path.exists(checkpoint_path):
            print(f"[Pipeline] Loading checkpoint from {checkpoint_path}...")
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            self.model.load_state_dict(state_dict, strict=False)
            print("[Pipeline] Checkpoint loaded successfully.")
        else:
            print(f"[Pipeline] Checkpoint not found at {checkpoint_path}. Running with initialized weights.")
        self.model.eval()

    def _translate_indic_cached(self, text: str) -> Tuple[str, str]:
        if not text or text.startswith("[") or text.startswith("Perform"):
            return "", ""
        if text not in self._indic_cache:
            hi_res = self.hi_translator.translate([text])
            kn_res = self.kn_translator.translate([text])
            self._indic_cache[text] = (
                hi_res[0] if hi_res else "",
                kn_res[0] if kn_res else "",
            )
        return self._indic_cache[text]

    def reset_live_state(self):
        self.live_coords_buf.clear()
        self.live_vis_buf.clear()
        self.live_probs_buf.clear()
        self.live_stale_frames = 0
        self.live_prediction = "Perform ISL signs in front of the camera..."
        self.live_conf_text = "Buffer cleared — ready for next sign."
        self.live_hi = ""
        self.live_kn = ""
        return self.live_prediction, self.live_hi, self.live_kn, self.live_conf_text

    def live_process_frame(self, frame_rgb: Optional[np.ndarray]) -> Tuple[np.ndarray, str, str, str, str]:
        """Real-time frame processor using identical 542-d Stream K normalization as training."""
        if frame_rgb is None:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(blank, "Awaiting Camera Stream...", (160, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
            return blank, self.live_prediction, self.live_hi, self.live_kn, "0.0 FPS"

        now = time.time()
        dt = now - self.live_last_time
        self.live_last_time = now
        if dt > 0:
            self.live_fps_smooth = 0.85 * self.live_fps_smooth + 0.15 * (1.0 / dt)

        frame_resized = cv2.resize(frame_rgb, (640, 480))
        frame_bgr = cv2.cvtColor(frame_resized, cv2.COLOR_RGB2BGR)

        ke: Optional[KeypointExtractor] = self.extractors.get("K", None)
        plm, lhm, rhm, flm = (None, None, None, None)
        if ke is not None:
            plm, lhm, rhm, flm = ke.detect_landmarks(frame_resized)

        hands_active = (lhm is not None or rhm is not None)
        vis_bgr = draw_futuristic_hands_and_pose(frame_bgr, plm, lhm, rhm)

        if ke is not None:
            norm_coords, lh_vis, rh_vis = ke.landmarks_to_normalized_coords(plm, lhm, rhm, flm)
            self.live_coords_buf.append(norm_coords)
            self.live_vis_buf.append([lh_vis, rh_vis])
        self.live_frame_count += 1

        # Infer smoothly every 5 frames when hands are active and >= 12 frames buffered
        if hands_active and len(self.live_coords_buf) >= 12 and (self.live_frame_count % 5 == 0):
            try:
                coords_arr = np.stack(list(self.live_coords_buf), axis=0)
                vis_arr = np.stack(list(self.live_vis_buf), axis=0)
                feats_542 = KeypointExtractor.sequence_to_features(coords_arr, vis_arr).astype(np.float32)
                feats_542 = interpolate_dropped_hands(feats_542)

                # Motion energy gate across left & right hand velocities (dims 297..423)
                hand_vel = float(np.linalg.norm(feats_542[-min(8, len(feats_542)):, 297:423], axis=-1).mean())

                if self.classifier is not None and hand_vel > 0.03:
                    k_tensor = torch.from_numpy(feats_542).float().unsqueeze(0).to(self.device)
                    mask = torch.ones((1, feats_542.shape[0]), dtype=torch.bool, device=self.device)
                    with torch.no_grad():
                        logits, _ = self.classifier({"K": k_tensor}, mask=mask)
                        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()

                    self.live_probs_buf.append(probs)
                    avg_probs = np.mean(list(self.live_probs_buf), axis=0)
                    top_idxs = np.argsort(-avg_probs)[:3]
                    best_idx = int(top_idxs[0])
                    best_conf = float(avg_probs[best_idx])
                    best_label = self.classifier.class_names[best_idx]

                    top3_str = " | ".join(
                        f"{self.classifier.class_names[int(i)]} ({avg_probs[int(i)]*100:.0f}%)"
                        for i in top_idxs
                    )
                    if best_conf >= 0.58:
                        self.live_prediction = best_label
                        self.live_conf_text = f"{self.live_fps_smooth:.1f} FPS | {top3_str}"
                        self.live_hi, self.live_kn = self._translate_indic_cached(best_label)
                        self.live_stale_frames = 0
                    else:
                        self.live_stale_frames += 5
                        self.live_conf_text = f"{self.live_fps_smooth:.1f} FPS | Uncertain ({best_conf*100:.0f}%): {top3_str}"
                        if self.live_stale_frames >= 15:
                            self.live_prediction = "Uncertain / Untrained Sign"
                            self.live_hi, self.live_kn = "", ""
                elif self.classifier is not None:
                    self.live_stale_frames += 5
                    self.live_conf_text = f"{self.live_fps_smooth:.1f} FPS | Hold steady or sign clearly (energy={hand_vel:.2f})"
                    if self.live_stale_frames >= 20:
                        self.live_probs_buf.clear()
                        self.live_prediction = "Perform ISL signs in front of the camera..."
                        self.live_hi, self.live_kn = "", ""
            except Exception as e:
                print("[Live Error]", e)
        elif not hands_active:
            self.live_stale_frames += 1
            if self.live_stale_frames >= 18:
                self.live_probs_buf.clear()
                self.live_prediction = "Perform ISL signs in front of the camera..."
                self.live_hi, self.live_kn = "", ""

        final_bgr = draw_hud_header_and_footer(
            vis_bgr,
            fps=self.live_fps_smooth,
            current_prediction=self.live_prediction,
            hi_text=self.live_hi,
            kn_text=self.live_kn,
            tracking_active=hands_active
        )
        final_rgb = cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB)
        status_out = self.live_conf_text if self.classifier is not None else f"{self.live_fps_smooth:.1f} FPS"
        return final_rgb, self.live_prediction, self.live_hi, self.live_kn, status_out

    def process_video(self, video_path: str, num_beams: int = 5, max_new_tokens: int = 64):
        """Process recorded or uploaded ISL video with classifier & full multi-stream fusion."""
        t0 = time.time()
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        if raw_fps is None or raw_fps <= 0 or raw_fps > 60 or np.isnan(raw_fps):
            norm_fps = 25.0
        else:
            norm_fps = float(raw_fps)

        stem = self._resolve_clip_id(video_path)
        feats = {}
        for s in self.streams:
            for cache_root in ["cache_include", "cache"]:
                cache_file = Path(cache_root) / s / f"{stem}.npy"
                if cache_file.exists():
                    arr = np.load(cache_file)
                    feats[s] = torch.from_numpy(arr).float().unsqueeze(0).to(self.device)
                    break
            if s not in feats:
                raw_feats = self.extractors[s].extract_from_video(video_path)
                feats[s] = torch.from_numpy(raw_feats).float().unsqueeze(0).to(self.device)

        k_tensor = feats.get("K", None)
        hands_present = True
        if k_tensor is not None:
            # Check visibility flags (dims 540..542) or non-zero hand coordinates (dims 27..153)
            vis_sum = torch.count_nonzero(k_tensor[0, :, 540:542]) if k_tensor.size(-1) >= 542 else 0
            coord_sum = torch.count_nonzero(k_tensor[0, :, 27:153])
            if vis_sum == 0 and coord_sum == 0:
                hands_present = False

        if not hands_present:
            warning_msg = "[⚠️ Warning: No hands detected in video! Please make sure your hands are raised in front of the camera.]"
            dt = time.time() - t0
            fps_speed = total_frames / max(dt, 1e-4)
            tracked_video = self.render_tracking_overlay(video_path, fps=norm_fps)
            return warning_msg, dt, fps_speed, tracked_video

        en_translation = ""
        # Run 91.74% Multi-Stream Ensemble when available
        if self.ensemble_models and k_tensor is not None:
            ens_feats = {}
            for s, t_val in feats.items():
                arr = t_val[0].cpu().numpy().astype(np.float32)
                if len(arr) > 128:
                    arr = arr[np.linspace(0, len(arr) - 1, 128).astype(int)]
                if s == "K" and arr.shape[-1] == 542:
                    arr = interpolate_dropped_hands(arr)
                ens_feats[s] = torch.from_numpy(arr).unsqueeze(0).to(self.device)
            mask = torch.ones((1, ens_feats["K"].size(1)), dtype=torch.bool, device=self.device)

            probs_sum = None
            w_sum = 0.0
            with torch.no_grad():
                for w_m, m_cls, strms in self.ensemble_models:
                    if all(s in ens_feats for s in strms):
                        logits, _ = m_cls({s: ens_feats[s] for s in strms}, mask=mask)
                        p = torch.softmax(logits[0], dim=-1).cpu().numpy()
                        probs_sum = p * w_m if probs_sum is None else probs_sum + p * w_m
                        w_sum += w_m
            if probs_sum is not None and w_sum > 0:
                probs_avg = probs_sum / w_sum
                best_idx = int(np.argmax(probs_avg))
                best_prob = float(probs_avg[best_idx])
                best_cls = self.ensemble_models[0][1].class_names[best_idx]
                if best_prob >= 0.55:
                    en_translation = f"{best_cls} ({best_prob*100:.1f}%)"

        if not en_translation:
            with torch.no_grad():
                gen_ids = self.model.translate(
                    feats=feats,
                    num_beams=num_beams,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=2,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=2
                )
                raw_gen = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]
                words = raw_gen.split()
                deduped = []
                for w in words:
                    if not deduped or w.lower() != deduped[-1].lower():
                        deduped.append(w)
                en_translation = " ".join(deduped).strip()

        dt = time.time() - t0
        fps_speed = total_frames / max(dt, 1e-4)
        tracked_video = self.render_tracking_overlay(video_path, fps=norm_fps)
        return en_translation, dt, fps_speed, tracked_video

    def render_tracking_overlay(self, video_path: str, fps: float = 25.0) -> Optional[str]:
        """Render futuristic cyan/magenta neural hand skeleton overlay on input video at normal human speed."""
        try:
            out_dir = Path("data/outputs")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"tracked_{Path(video_path).stem}.mp4"

            cap = cv2.VideoCapture(video_path)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            safe_fps = min(max(fps, 20.0), 30.0)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, safe_fps, (w, h))

            ke: Optional[KeypointExtractor] = self.extractors.get("K", None)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                plm, lhm, rhm = None, None, None
                if ke is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    plm, lhm, rhm, _ = ke.detect_landmarks(rgb)
                annotated = draw_futuristic_hands_and_pose(frame, plm, lhm, rhm)
                writer.write(annotated)
            cap.release()
            writer.release()
            return str(out_path)
        except Exception as e:
            print("[Warning] Could not render tracking overlay:", e)
            return None


def build_app(pipeline: TranslationPipeline):
    sample_videos = []
    for folder in ["data/raw/include", "data/raw/real"]:
        d = Path(folder)
        if d.exists():
            for p in sorted(list(d.rglob("*.MOV")) + list(d.rglob("*.mp4")))[:6]:
                if str(p) not in sample_videos:
                    sample_videos.append(str(p))

    def translate_video_fn(upload_file, target_langs, num_beams, max_new_tokens):
        if not upload_file:
            return None, "Please select or upload a video clip first.", "", "", "0.0s", "0.0"

        en_text, dt, fps, tracked_path = pipeline.process_video(
            upload_file,
            num_beams=int(num_beams),
            max_new_tokens=int(max_new_tokens)
        )
        clean_en = en_text.split(" (")[0].strip() if " (" in en_text and en_text.endswith("%)") else en_text

        hi_text = ""
        kn_text = ""
        if "Hindi (हिंदी)" in target_langs and not en_text.startswith("[⚠️"):
            hi_text = pipeline.hi_translator.translate([clean_en])[0]
        if "Kannada (ಕನ್ನಡ)" in target_langs and not en_text.startswith("[⚠️"):
            kn_text = pipeline.kn_translator.translate([clean_en])[0]

        return tracked_path, en_text, hi_text, kn_text, f"{dt:.2f} seconds", f"{fps:.1f} frames/sec"

    vocab_info = ""
    if pipeline.classifier is not None:
        vocab_info = f"**Active Live Vocabulary ({pipeline.classifier.num_classes} signs):** " + ", ".join(pipeline.classifier.class_names)

    with gr.Blocks(title="ISL Neural Translation & Live Tracking", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            f"""
            # 🇮🇳 Continuous Indian Sign Language (ISL) Translation
            ### End-to-End Spatial-Temporal Transformer with Futuristic Neural Hand Tracking
            Translate ISL video & live camera streams into **English**, **Hindi (हिंदी)**, and **Kannada (ಕನ್ನಡ)**.
            {vocab_info}
            """
        )

        with gr.Tabs():
            with gr.Tab("⚡ Live Real-Time Futuristic Tracker"):
                gr.Markdown(
                    """
                    ### 📹 Live Continuous Mirror & Neural Skeleton Tracking
                    Turn on your webcam below. MediaPipe tracks both hands and upper body in **real-time** using exact
                    2D mid-shoulder normalization and wrist-centered handshape channels, translating active gestures continuously.
                    """
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        live_webcam = gr.Image(sources=["webcam"], streaming=True, label="Live Camera Input")
                        reset_btn = gr.Button("🔄 Clear Sign Buffer", variant="secondary")
                        gr.Markdown(
                            """
                            > **💡 Framing & Sign Guidelines:**
                            > 1. **Step back** so your head, shoulders, and **both hands** are inside the camera frame.
                            > 2. **Hand Indicator:** Left Hand = 🟢 **Neon Cyan**, Right Hand = 🟣 **Hot Magenta**.
                            > 3. Perform a clear sign burst (1–2s) with natural motion — the Motion Energy Gate automatically locks onto active gestures.
                            """
                        )
                    with gr.Column(scale=1):
                        live_hud_view = gr.Image(label="⚡ Futuristic Neural HUD (Real-time Hand & Skeleton Tracking)")
                        live_en_pred = gr.Textbox(label="Live English Translation", value="Perform ISL signs in front of the camera...")
                        with gr.Row():
                            live_hi_pred = gr.Textbox(label="Hindi Translation (हिंदी)", value="")
                            live_kn_pred = gr.Textbox(label="Kannada Translation (ಕನ್ನಡ)", value="")
                        live_fps_meter = gr.Label(label="Stream Status / Top-3 Candidates", value="-- FPS")

                live_webcam.stream(
                    fn=pipeline.live_process_frame,
                    inputs=[live_webcam],
                    outputs=[live_hud_view, live_en_pred, live_hi_pred, live_kn_pred, live_fps_meter],
                    stream_every=0.08
                )
                reset_btn.click(
                    fn=pipeline.reset_live_state,
                    inputs=[],
                    outputs=[live_en_pred, live_hi_pred, live_kn_pred, live_fps_meter]
                )

            with gr.Tab("📁 Upload ISL Video / Real Clips"):
                with gr.Row():
                    with gr.Column(scale=1):
                        upload_input = gr.Video(label="Input ISL Video (Upload or Select Sample)", sources=["upload", "webcam"])
                        if sample_videos:
                            gr.Examples(
                                examples=sample_videos[:4],
                                inputs=upload_input,
                                label="Sample Real Human ISL Clips"
                            )

                        target_langs = gr.CheckboxGroup(
                            choices=["Hindi (हिंदी)", "Kannada (ಕನ್ನಡ)"],
                            value=["Hindi (हिंदी)", "Kannada (ಕನ್ನಡ)"],
                            label="Additional Indic Target Languages"
                        )
                        with gr.Accordion("Decoding Parameters", open=False):
                            num_beams = gr.Slider(minimum=1, maximum=8, value=5, step=1, label="Beam Search Width")
                            max_new_tokens = gr.Slider(minimum=16, maximum=128, value=64, step=8, label="Max New Tokens")

                        translate_btn = gr.Button("Translate Sign Language Video", variant="primary")

                    with gr.Column(scale=1):
                        out_tracked = gr.Video(label="Futuristic Neural Tracking Overlay (1x Normal Playback Speed)", autoplay=True)
                        out_en = gr.Textbox(label="English Translation", lines=2, placeholder="English translation will appear here...")
                        out_hi = gr.Textbox(label="Hindi Translation (हिंदी)", lines=1, placeholder="Hindi translation...")
                        out_kn = gr.Textbox(label="Kannada Translation (ಕನ್ನಡ)", lines=1, placeholder="Kannada translation...")

                        with gr.Row():
                            out_timing = gr.Label(label="Processing Latency")
                            out_speed = gr.Label(label="Throughput (FPS)")

                translate_btn.click(
                    fn=translate_video_fn,
                    inputs=[upload_input, target_langs, num_beams, max_new_tokens],
                    outputs=[out_tracked, out_en, out_hi, out_kn, out_timing, out_speed]
                )

            with gr.Tab("💻 Desktop 60 FPS Native Mode"):
                gr.Markdown(
                    """
                    ### 🚀 Native 60 FPS GPU-Accelerated Desktop Window
                    For zero browser latency and full 60 FPS performance directly on your RTX 3050 GPU,
                    run the native desktop tracker from PowerShell or CMD:

                    ```powershell
                    cd "c:\\DL Project"
                    .\\.venv\\Scripts\\python scripts\\live_tracker.py
                    ```

                    **Keyboard Controls in Desktop Window:**
                    - **SPACE**: Force inference on recent hand gesture sequence
                    - **C**: Clear buffer & current translation banner
                    - **Q / ESC**: Exit desktop tracker
                    """
                )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/include_laptop.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    pipeline = TranslationPipeline(config_path=args.config, checkpoint_path=args.checkpoint)
    app = build_app(pipeline)
    app.launch(server_port=args.port, share=False)

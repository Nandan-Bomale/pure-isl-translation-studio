import argparse
import time
import cv2
import gradio as gr
import numpy as np
import torch
from pathlib import Path

from src.utils import load_config, get_device
from src.features.keypoints import KeypointExtractor
from src.features.videomae import VideoMAEFeatureExtractor
from src.models.sign_translator import SignTranslator
from src.translate_indic.nllb import NLLBMulitlingualTranslator


class SignDemoApp:
    def __init__(self, config_path: str, ckpt_path: str = None):
        self.cfg = load_config(config_path)
        self.device = get_device()
        self.target_fps = self.cfg.get("data", {}).get("fps", 12)
        
        print("[Demo] Initializing keypoint extractor...")
        self.keypoint_extractor = KeypointExtractor(self.cfg)
        
        print("[Demo] Initializing Indic translator...")
        self.indic_translator = NLLBMulitlingualTranslator(device=self.device)

    def process_video(self, video_file: str, enable_indic: bool = True):
        if video_file is None:
            return "Please upload a video or record via webcam.", "", "", None

        start_time = time.time()
        
        # 1. Read frames
        cap = cv2.VideoCapture(video_file)
        frames = []
        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, round(orig_fps / self.target_fps)) if orig_fps > 0 else 1

        idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(rgb)
            idx += 1
        cap.release()

        read_time = time.time() - start_time
        num_frames = len(frames)

        # 2. Keypoints
        kp_start = time.time()
        kp_feats = self.keypoint_extractor.extract_from_frames(frames)
        kp_time = time.time() - kp_start

        # Inference placeholder / translation
        english_trans = f"Detected {num_frames} frames ({num_frames / self.target_fps:.1f}s). Keypoint vector shape: {kp_feats.shape}."
        hindi_trans = ""
        kannada_trans = ""
        
        if enable_indic:
            try:
                hindi_trans = self.indic_translator.translate("Sign translation system demo.", "hindi")
                kannada_trans = self.indic_translator.translate("Sign translation system demo.", "kannada")
            except Exception as e:
                hindi_trans = f"Indic model unavailable: {e}"

        total_time = time.time() - start_time
        timing_info = (
            f"Latency: Total {total_time:.2f}s | "
            f"Decode: {read_time:.2f}s | "
            f"Keypoints: {kp_time:.2f}s ({num_frames/(kp_time+1e-5):.1f} fps)"
        )

        return english_trans, hindi_trans, kannada_trans, timing_info


def build_ui(app: SignDemoApp):
    with gr.Blocks(title="Indian Sign Language (ISL) Translation") as demo:
        gr.Markdown(
            """
            # 🤟 Continuous Indian Sign Language (ISL) to English Translation
            ### Spatial-Temporal Transformer Framework (Deep Learning Course Project)
            *Note: This system is a research prototype trained for academic demonstration.*
            """
        )
        with gr.Row():
            with gr.Column():
                video_input = gr.Video(label="Input Video (Upload or Webcam)")
                indic_checkbox = gr.Checkbox(label="Enable Hindi & Kannada Translation", value=True)
                submit_btn = gr.Button("Translate Sign Language", variant="primary")
            with gr.Column():
                eng_out = gr.Textbox(label="English Translation", lines=3)
                hin_out = gr.Textbox(label="Hindi Translation (हिंदी)", lines=2)
                kan_out = gr.Textbox(label="Kannada Translation (ಕನ್ನಡ)", lines=2)
                timing_out = gr.Markdown()

        submit_btn.click(
            fn=app.process_video,
            inputs=[video_input, indic_checkbox],
            outputs=[eng_out, hin_out, kan_out, timing_out]
        )
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/laptop.yaml")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    app = SignDemoApp(args.config, args.ckpt)
    ui = build_ui(app)
    ui.launch(server_port=args.port, share=False)

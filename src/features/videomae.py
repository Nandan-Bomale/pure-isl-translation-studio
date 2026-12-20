from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch
from .base import BaseFeatureExtractor


class VideoMAEFeatureExtractor(BaseFeatureExtractor):
    """Extract temporal video representations using frozen VideoMAE-base."""
    def __init__(self, cfg: Dict[str, Any], device: Optional[torch.device] = None):
        super().__init__(cfg)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        v_cfg = cfg.get("features", {}).get("video", {})
        self.model_name = v_cfg.get("model", "MCG-NJU/videomae-base-finetuned-kinetics")
        self.window_size = v_cfg.get("window", 16)
        self.stride = v_cfg.get("stride", 4)
        self.target_fps = cfg.get("data", {}).get("fps", 12)
        
        self.processor = None
        self.model = None

    def _init_model(self):
        from transformers import AutoImageProcessor, VideoMAEModel
        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        # Use fp16 for fast inference and low VRAM
        self.model = VideoMAEModel.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def extract_from_frames(self, frames: List[np.ndarray]) -> np.ndarray:
        """Process list of RGB frames with a sliding 16-frame window."""
        if self.model is None:
            self._init_model()

        num_frames = len(frames)
        if num_frames < self.window_size:
            # Pad with last frame if sequence is shorter than window
            pad_count = self.window_size - num_frames
            frames = frames + [frames[-1]] * pad_count
            num_frames = len(frames)

        # Generate window frame indices
        windows = []
        for start_idx in range(0, num_frames - self.window_size + 1, self.stride):
            win_frames = frames[start_idx : start_idx + self.window_size]
            windows.append(win_frames)

        if len(windows) == 0:
            windows = [frames[: self.window_size]]

        features = []
        # Process in mini-batches to prevent VRAM spikes
        batch_size = 4
        for i in range(0, len(windows), batch_size):
            batch_windows = windows[i : i + batch_size]  # List of lists of 16 frames
            # VideoMAE processor expects list of lists of RGB frames: (B, 16, H, W, 3)
            inputs = self.processor(batch_windows, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(
                self.device,
                dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            )
            
            outputs = self.model(pixel_values=pixel_values)
            # outputs.last_hidden_state: (B, num_tokens, 768)
            # Mean pool over spatial-temporal patch tokens to obtain 768-d representation per window
            pooled = outputs.last_hidden_state.mean(dim=1)  # (B, 768)
            features.append(pooled.cpu().to(torch.float16).numpy())

        return np.concatenate(features, axis=0)  # (num_windows, 768)

    def extract_from_video(self, video_path: str) -> np.ndarray:
        cap = cv2.VideoCapture(video_path)
        frames = []
        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, round(orig_fps / self.target_fps)) if orig_fps > 0 else 1

        idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                frame_small = cv2.resize(frame, (224, 224))
                rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
                frames.append(rgb)
            idx += 1
        cap.release()

        if len(frames) == 0:
            raise ValueError(f"Could not read frames from video: {video_path}")

        return self.extract_from_frames(frames)

    def output_dim(self) -> int:
        return 768

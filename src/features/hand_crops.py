import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from .base import BaseFeatureExtractor
from .keypoints import letterbox_square


class HandCropExtractor(BaseFeatureExtractor):
    """Extract spatial hand detail by cropping hand regions and encoding with frozen DINOv2-small."""

    def __init__(self, cfg: Dict[str, Any], device: Optional[torch.device] = None):
        super().__init__(cfg)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        h_cfg = cfg.get("features", {}).get("hands", {})
        self.model_name = h_cfg.get("model", "facebook/dinov2-small")
        self.margin = h_cfg.get("margin", 0.3)
        self.target_fps = cfg.get("data", {}).get("fps", 12)

        self.processor = None
        self.model = None
        self.holistic = None
        self._mode = None

    def _init_model(self):
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        ).to(self.device)
        self.model.eval()

    def _init_mediapipe(self):
        import mediapipe as mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic"):
            self.mp_holistic = mp.solutions.holistic
            self.holistic = self.mp_holistic.Holistic(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._mode = "solutions"
        else:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import HolisticLandmarker, HolisticLandmarkerOptions
            import urllib.request
            model_path = Path("models/holistic_landmarker.task")
            if not model_path.exists():
                model_path.parent.mkdir(parents=True, exist_ok=True)
                url = "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task"
                urllib.request.urlretrieve(url, str(model_path))
            options = HolisticLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                min_face_landmarks_confidence=0.45,
                min_pose_landmarks_confidence=0.45,
                min_hand_landmarks_confidence=0.45,
            )
            self.holistic = HolisticLandmarker.create_from_options(options)
            self._mode = "tasks"

    def _crop_hand(self, img: np.ndarray, landmarks: Any) -> Optional[np.ndarray]:
        """Compute square bounding box around hand landmarks with margin and crop."""
        if landmarks is None:
            return None
        pts_list = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
        if len(pts_list) == 0:
            return None
        h, w = img.shape[:2]
        pts = np.array([[lm.x * w, lm.y * h] for lm in pts_list])
        min_x, min_y = pts.min(axis=0)
        max_x, max_y = pts.max(axis=0)

        box_w = max_x - min_x
        box_h = max_y - min_y
        size = max(box_w, box_h)
        if size < 5:
            return None

        pad = size * self.margin
        cx = (min_x + max_x) / 2.0
        cy = (min_y + max_y) / 2.0

        x1 = int(max(0, cx - (size / 2.0 + pad)))
        y1 = int(max(0, cy - (size / 2.0 + pad)))
        x2 = int(min(w, cx + (size / 2.0 + pad)))
        y2 = int(min(h, cy + (size / 2.0 + pad)))

        if x2 <= x1 or y2 <= y1:
            return None

        crop = img[y1:y2, x1:x2]
        crop_resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
        return crop_resized

    @torch.no_grad()
    def encode_precomputed_crops(self, crop_inputs: List[Tuple[Any, Any, Optional[np.ndarray]]]) -> np.ndarray:
        """Encode already-detected (raw_lhm, raw_rhm, sq_rgb) pairs without re-running MediaPipe."""
        if self.model is None:
            self._init_model()

        zero_crop = np.zeros((224, 224, 3), dtype=np.uint8)
        left_crops, right_crops, left_valid, right_valid = [], [], [], []
        for raw_lhm, raw_rhm, sq_rgb in crop_inputs:
            if sq_rgb is None:
                left_crops.append(zero_crop); left_valid.append(False)
                right_crops.append(zero_crop); right_valid.append(False)
                continue
            lc = self._crop_hand(sq_rgb, raw_lhm)
            if lc is not None:
                left_crops.append(lc); left_valid.append(True)
            else:
                left_crops.append(zero_crop); left_valid.append(False)
            rc = self._crop_hand(sq_rgb, raw_rhm)
            if rc is not None:
                right_crops.append(rc); right_valid.append(True)
            else:
                right_crops.append(zero_crop); right_valid.append(False)

        batch_size = 32

        def encode_crops(crops, valid_flags):
            # Only run DINOv2 forward passes on valid detected hands (much faster & cleaner!)
            valid_indices = [i for i, v in enumerate(valid_flags) if v]
            out = torch.zeros((len(crops), 384), device=self.device, dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
            for b in range(0, len(valid_indices), batch_size):
                idxs = valid_indices[b:b + batch_size]
                b_crops = [crops[i] for i in idxs]
                inputs = self.processor(images=b_crops, return_tensors="pt")
                px = inputs["pixel_values"].to(
                    self.device,
                    dtype=torch.float16 if torch.cuda.is_available() else torch.float32
                )
                feats = self.model(pixel_values=px).last_hidden_state[:, 0, :]
                out[idxs] = feats
            return out

        out_l = encode_crops(left_crops, left_valid)
        out_r = encode_crops(right_crops, right_valid)
        fused_hands = torch.cat([out_l, out_r], dim=-1).cpu().to(torch.float16).numpy()
        return fused_hands

    @torch.no_grad()
    def extract_from_frames(self, frames: List[np.ndarray]) -> np.ndarray:
        """Extract DINOv2 hand crop embeddings from a list of RGB frames."""
        if self.model is None:
            self._init_model()
        if self.holistic is None:
            self._init_mediapipe()

        import mediapipe as mp
        crop_inputs = []
        for frame in frames:
            sq_rgb, _ = letterbox_square(frame, 512)
            if self._mode == "solutions":
                results = self.holistic.process(sq_rgb)
                lhm = results.left_hand_landmarks if results.left_hand_landmarks else None
                rhm = results.right_hand_landmarks if results.right_hand_landmarks else None
            else:
                try:
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=sq_rgb)
                    results = self.holistic.detect(mp_image)
                    lhm = results.left_hand_landmarks if (results.left_hand_landmarks and len(results.left_hand_landmarks) > 0) else None
                    rhm = results.right_hand_landmarks if (results.right_hand_landmarks and len(results.right_hand_landmarks) > 0) else None
                except Exception:
                    self.holistic = None
                    self._init_mediapipe()
                    lhm, rhm = None, None
            crop_inputs.append((lhm, rhm, sq_rgb))
        return self.encode_precomputed_crops(crop_inputs)

    @torch.no_grad()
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
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(rgb)
            idx += 1
        cap.release()

        if len(frames) == 0:
            raise ValueError(f"Could not read frames from video: {video_path}")
        return self.extract_from_frames(frames)

    def output_dim(self) -> int:
        return 768  # 384 * 2

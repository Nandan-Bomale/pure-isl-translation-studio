import cv2
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from .base import BaseFeatureExtractor

# Selected Face Landmark indices (lips, eyebrows, eye contours)
FACE_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
FACE_EYEBROWS_LEFT = [70, 63, 105, 66, 107]
FACE_EYEBROWS_RIGHT = [336, 296, 334, 293, 300]
FACE_EYES = [33, 133, 159, 145, 362, 263, 386, 374]
FACE_SUBSET = FACE_LIPS + FACE_EYEBROWS_LEFT + FACE_EYEBROWS_RIGHT + FACE_EYES  # 39 points

# Upper body pose landmark indices: Nose, L/R shoulders, L/R elbows, L/R wrists, L/R hips
UPPER_POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24]  # 9 points

# Symmetric Left <-> Right index swaps for horizontal mirror augmentation on 90-point flattened coords
POSE_MIRROR_SWAP = [(1, 2), (3, 4), (5, 6), (7, 8)]


class _UnpaddedLandmark:
    """Lightweight MediaPipe-compatible landmark point after aspect-preserving unpadding."""
    __slots__ = ("x", "y", "z", "visibility")

    def __init__(self, x: float, y: float, z: float, visibility: float = 1.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


def letterbox_square(frame_rgb: np.ndarray, target_size: int = 512) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Resize RGB frame preserving aspect ratio into a square canvas (target_size x target_size).

    Returns:
        canvas: (target_size, target_size, 3) uint8 RGB image
        pad_info: (scale, pad_x_frac, pad_y_frac) needed to unmap normalized square coords back to native image
    """
    h, w = frame_rgb.shape[:2]
    if h == target_size and w == target_size:
        return frame_rgb, (1.0, 0.0, 0.0)
    scale = float(target_size) / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    pad_x_frac = float(pad_x) / float(target_size)
    pad_y_frac = float(pad_y) / float(target_size)
    content_frac_w = float(new_w) / float(target_size)
    content_frac_h = float(new_h) / float(target_size)
    return canvas, (pad_x_frac, pad_y_frac, content_frac_w, content_frac_h)


def unpad_landmarks(landmarks: Any, pad_info: Tuple[float, float, float, float]) -> Any:
    """Map MediaPipe normalized [0, 1] square-canvas coords into isotropic pixel-proportional coords."""
    if landmarks is None:
        return None
    pts = landmarks.landmark if hasattr(landmarks, "landmark") else landmarks
    pad_x, pad_y, cw, ch = pad_info
    # Preserve isotropic 1:1 spatial units divided by max_dim (so x and y have identical physical scale!)
    aspect = cw / max(ch, 1e-6)
    out = []
    for lm in pts:
        # Undo square canvas padding first -> native [0, 1] fraction, then scale X by aspect_w/max_side
        nx = (float(lm.x) - pad_x) / max(cw, 1e-6)
        ny = (float(lm.y) - pad_y) / max(ch, 1e-6)
        if aspect >= 1.0:
            ix, iy = nx, ny / aspect
        else:
            ix, iy = nx * aspect, ny
        raw_vis = getattr(lm, "visibility", None)
        vis = 1.0 if raw_vis is None else float(raw_vis)
        out.append(_UnpaddedLandmark(ix, iy, float(lm.z), vis))
    return out


class KeypointExtractor(BaseFeatureExtractor):
    """Extract normalized skeletal landmarks using MediaPipe Holistic (aspect- and FPS-invariant)."""

    def __init__(self, cfg: Dict[str, Any], running_mode: str = "IMAGE"):
        super().__init__(cfg)
        self.target_fps = float(cfg.get("data", {}).get("fps", 12))
        self.running_mode = running_mode.upper()
        self.holistic = None
        self._mode = None
        self._last_ts_ms = -1
        self._init_mediapipe()

    def _init_mediapipe(self):
        import mediapipe as mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic"):
            self.mp_holistic = mp.solutions.holistic
            self.holistic = self.mp_holistic.Holistic(
                static_image_mode=(self.running_mode == "IMAGE"),
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self._mode = "solutions"
        else:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import HolisticLandmarker, HolisticLandmarkerOptions, RunningMode
            import urllib.request

            model_path = Path("models/holistic_landmarker.task")
            if not model_path.exists():
                model_path.parent.mkdir(parents=True, exist_ok=True)
                url = "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task"
                urllib.request.urlretrieve(url, str(model_path))

            mp_mode = RunningMode.VIDEO if self.running_mode == "VIDEO" else RunningMode.IMAGE
            options = HolisticLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp_mode,
                min_face_landmarks_confidence=0.45,
                min_pose_landmarks_confidence=0.45,
                min_hand_landmarks_confidence=0.45,
            )
            self.holistic = HolisticLandmarker.create_from_options(options)
            self._mode = "tasks"
            self._last_ts_ms = -1

    def detect_landmarks_raw_and_unpadded(
        self, frame_rgb: np.ndarray, timestamp_ms: Optional[int] = None, target_size: int = 512
    ) -> Tuple[Any, Any, Any, Any, Tuple[Any, Any]]:
        """Run Holistic on aspect-preserving square ROI; return unpadded landmarks plus raw hand lists for cropping."""
        if self.holistic is None:
            self._init_mediapipe()

        import mediapipe as mp

        if self._mode == "solutions":
            results = self.holistic.process(frame_rgb)
            plm = results.pose_landmarks.landmark if results.pose_landmarks else None
            lhm = results.left_hand_landmarks.landmark if results.left_hand_landmarks else None
            rhm = results.right_hand_landmarks.landmark if results.right_hand_landmarks else None
            flm = results.face_landmarks.landmark if results.face_landmarks else None
            return plm, lhm, rhm, flm, (lhm, rhm)

        try:
            sq_rgb, pad_info = letterbox_square(frame_rgb, target_size)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=sq_rgb)
            if self.running_mode == "VIDEO":
                if timestamp_ms is None:
                    timestamp_ms = max(0, self._last_ts_ms + 33)
                if timestamp_ms <= self._last_ts_ms:
                    timestamp_ms = self._last_ts_ms + 1
                self._last_ts_ms = timestamp_ms
                results = self.holistic.detect_for_video(mp_image, timestamp_ms)
            else:
                results = self.holistic.detect(mp_image)

            raw_plm = results.pose_landmarks if (results.pose_landmarks and len(results.pose_landmarks) > 0) else None
            raw_lhm = results.left_hand_landmarks if (results.left_hand_landmarks and len(results.left_hand_landmarks) > 0) else None
            raw_rhm = results.right_hand_landmarks if (results.right_hand_landmarks and len(results.right_hand_landmarks) > 0) else None
            raw_flm = results.face_landmarks if (results.face_landmarks and len(results.face_landmarks) > 0) else None

            if isinstance(pad_info, tuple) and len(pad_info) == 4:
                plm = unpad_landmarks(raw_plm, pad_info)
                lhm = unpad_landmarks(raw_lhm, pad_info)
                rhm = unpad_landmarks(raw_rhm, pad_info)
                flm = unpad_landmarks(raw_flm, pad_info)
            else:
                plm, lhm, rhm, flm = raw_plm, raw_lhm, raw_rhm, raw_flm

            return plm, lhm, rhm, flm, (raw_lhm, raw_rhm, sq_rgb)
        except Exception:
            self.holistic = None
            self._init_mediapipe()
            return None, None, None, None, (None, None, None)

    def detect_landmarks(self, frame_rgb: np.ndarray, timestamp_ms: Optional[int] = None) -> Tuple[Any, Any, Any, Any]:
        """Run MediaPipe Holistic detection on a single RGB frame (aspect-preserving)."""
        plm, lhm, rhm, flm, _ = self.detect_landmarks_raw_and_unpadded(frame_rgb, timestamp_ms=timestamp_ms)
        return plm, lhm, rhm, flm

    @staticmethod
    def landmarks_to_normalized_coords(plm: Any, lhm: Any, rhm: Any, flm: Any = None) -> Tuple[np.ndarray, float, float]:
        """Convert MediaPipe landmarks to mid-shoulder 2D centered & scaled 270-d coords.

        Falls back gracefully to inter-ocular temple scale when shoulders are cropped out in close-up webcams.
        """
        mid_xy = np.array([0.5, 0.5], dtype=np.float32)
        pose_z_ref = 0.0
        body_scale = 0.0

        # Check pose shoulder visibility and non-zero span
        shoulders_valid = False
        if plm is not None and len(plm) > 12:
            ls_vis = float(getattr(plm[11], "visibility", 1.0))
            rs_vis = float(getattr(plm[12], "visibility", 1.0))
            ls = np.array([plm[11].x, plm[11].y, plm[11].z], dtype=np.float32)
            rs = np.array([plm[12].x, plm[12].y, plm[12].z], dtype=np.float32)
            dist_2d = float(np.linalg.norm(ls[:2] - rs[:2]))
            in_bounds = (-0.1 <= ls[0] <= 1.1) and (-0.1 <= rs[0] <= 1.1) and (-0.1 <= ls[1] <= 1.15) and (-0.1 <= rs[1] <= 1.15)
            if dist_2d > 0.06 and min(ls_vis, rs_vis) >= 0.3 and in_bounds:
                mid_xy = (ls[:2] + rs[:2]) / 2.0
                pose_z_ref = float((ls[2] + rs[2]) / 2.0)
                body_scale = dist_2d
                shoulders_valid = True

        # Fallback 1: Face outer eye corners (indices 33, 263) -> shoulder width ~ 3.1 * inter-ocular width
        if not shoulders_valid and flm is not None and len(flm) > 263:
            le = np.array([flm[33].x, flm[33].y], dtype=np.float32)
            re = np.array([flm[263].x, flm[263].y], dtype=np.float32)
            eye_dist = float(np.linalg.norm(le - re))
            if eye_dist > 0.02:
                body_scale = eye_dist * 3.15
                eye_mid = (le + re) / 2.0
                mid_xy = np.array([eye_mid[0], eye_mid[1] + 0.72 * body_scale], dtype=np.float32)
                pose_z_ref = float(flm[1].z) if len(flm) > 1 else 0.0
                shoulders_valid = True

        # Fallback 2: Nose-based empirical scale if only partial face/pose exists
        if not shoulders_valid and plm is not None and len(plm) > 0:
            body_scale = 0.28
            mid_xy = np.array([float(plm[0].x), float(plm[0].y) + 0.22], dtype=np.float32)
            pose_z_ref = float(plm[0].z)
            shoulders_valid = True

        if body_scale < 1e-4:
            body_scale = 0.28

        if plm is not None and len(plm) >= 25:
            pose_arr = np.array([[plm[idx].x, plm[idx].y, plm[idx].z] for idx in UPPER_POSE_INDICES], dtype=np.float32)
            pose_arr[:, :2] = (pose_arr[:, :2] - mid_xy) / body_scale
            pose_arr[:, 2] = (pose_arr[:, 2] - pose_z_ref) / body_scale
        else:
            pose_arr = np.zeros((len(UPPER_POSE_INDICES), 3), dtype=np.float32)

        lh_vis = 1.0 if lhm is not None else 0.0
        rh_vis = 1.0 if rhm is not None else 0.0

        if lhm is not None:
            lh_arr = np.array([[lm.x, lm.y, lm.z] for lm in lhm], dtype=np.float32)
            lh_arr[:, :2] = (lh_arr[:, :2] - mid_xy) / body_scale
            lh_arr[:, 2] = (lh_arr[:, 2] - lh_arr[0, 2]) / body_scale
        else:
            lh_arr = np.zeros((21, 3), dtype=np.float32)

        if rhm is not None:
            rh_arr = np.array([[lm.x, lm.y, lm.z] for lm in rhm], dtype=np.float32)
            rh_arr[:, :2] = (rh_arr[:, :2] - mid_xy) / body_scale
            rh_arr[:, 2] = (rh_arr[:, 2] - rh_arr[0, 2]) / body_scale
        else:
            rh_arr = np.zeros((21, 3), dtype=np.float32)

        if flm is not None:
            face_arr = np.zeros((len(FACE_SUBSET), 3), dtype=np.float32)
            nose_z = flm[1].z if len(flm) > 1 else 0.0
            for j, idx in enumerate(FACE_SUBSET):
                if idx < len(flm):
                    lm = flm[idx]
                    face_arr[j] = [
                        (lm.x - mid_xy[0]) / body_scale,
                        (lm.y - mid_xy[1]) / body_scale,
                        (lm.z - nose_z) / body_scale,
                    ]
        else:
            face_arr = np.zeros((len(FACE_SUBSET), 3), dtype=np.float32)

        all_pts = np.concatenate([pose_arr, lh_arr, rh_arr, face_arr], axis=0)
        return all_pts.flatten(), lh_vis, rh_vis

    @staticmethod
    def resample_coords_by_time(
        coords_arr: np.ndarray,
        vis_arr: np.ndarray,
        timestamps: np.ndarray,
        target_fps: float = 12.5,
        trim_idle: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Time-normalize arbitrary webcam frame timings to an exact constant sampling rate (e.g. 12.5 Hz)."""
        if len(coords_arr) < 2:
            return coords_arr, vis_arr

        if trim_idle:
            active_idx = np.where((vis_arr[:, 0] > 0.5) | (vis_arr[:, 1] > 0.5))[0]
            if len(active_idx) >= 2:
                s_idx = max(0, int(active_idx[0]) - 1)
                e_idx = min(len(coords_arr), int(active_idx[-1]) + 2)
                coords_arr = coords_arr[s_idx:e_idx]
                vis_arr = vis_arr[s_idx:e_idx]
                timestamps = timestamps[s_idx:e_idx]

        t0, t1 = float(timestamps[0]), float(timestamps[-1])
        dur = t1 - t0
        if dur <= 1e-3 or len(coords_arr) < 2:
            return coords_arr, vis_arr

        n_out = max(6, min(150, int(round(dur * target_fps)) + 1))
        t_uniform = np.linspace(t0, t1, n_out, dtype=np.float64)
        out_coords = np.zeros((n_out, coords_arr.shape[1]), dtype=np.float32)
        for d in range(coords_arr.shape[1]):
            out_coords[:, d] = np.interp(t_uniform, timestamps, coords_arr[:, d])

        out_vis = np.zeros((n_out, 2), dtype=np.float32)
        for v in range(2):
            out_vis[:, v] = (np.interp(t_uniform, timestamps, vis_arr[:, v]) >= 0.5).astype(np.float32)
        return out_coords, out_vis

    @staticmethod
    def sequence_to_features(coords_arr: np.ndarray, vis_flags_arr: np.ndarray) -> np.ndarray:
        """Append first-order velocity and visibility flags to normalized coordinates -> (T, 542)."""
        vel_arr = np.zeros_like(coords_arr, dtype=np.float32)
        if len(coords_arr) > 1:
            vel_arr[1:] = coords_arr[1:] - coords_arr[:-1]
        return np.concatenate([coords_arr, vel_arr, vis_flags_arr], axis=-1).astype(np.float16)

    def extract_from_frames(
        self, frames: List[np.ndarray], return_crop_inputs: bool = False
    ) -> Any:
        """Process list of RGB frames and extract normalized keypoint vectors."""
        coords_list = []
        vis_flags_list = []
        crop_inputs = []

        for idx, frame in enumerate(frames):
            ts_ms = int(round(idx * 1000.0 / max(self.target_fps, 1.0))) if self.running_mode == "VIDEO" else None
            plm, lhm, rhm, flm, raw_tuple = self.detect_landmarks_raw_and_unpadded(frame, timestamp_ms=ts_ms)
            norm_coords, lh_vis, rh_vis = self.landmarks_to_normalized_coords(plm, lhm, rhm, flm)
            coords_list.append(norm_coords)
            vis_flags_list.append([lh_vis, rh_vis])
            if return_crop_inputs:
                crop_inputs.append(raw_tuple)

        coords_arr = np.array(coords_list, dtype=np.float32)
        vis_flags_arr = np.array(vis_flags_list, dtype=np.float32)
        feats = self.sequence_to_features(coords_arr, vis_flags_arr)
        if return_crop_inputs:
            return feats, crop_inputs
        return feats

    def _detect_dual_signer(self, cap: cv2.VideoCapture, frame_w: int, frame_h: int) -> bool:
        """Detect whether a wide video contains two side-by-side signers (e.g. ISLRTC dialogues).

        Requires both halves to contain an upper-body pose in >=3/4 probe frames AND the full-frame
        dominant nose X to sit off-center (median |nose_x - 0.5| >= 0.10), avoiding false triggers
        on centered single-signer 16:9 clips.
        """
        if frame_w <= 0 or frame_h <= 0 or (frame_w / max(frame_h, 1)) <= 1.45:
            return False
        total_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_vid < 8:
            return False

        both_pose = 0
        offcenter_dists: List[float] = []
        for frac in (0.15, 0.40, 0.65, 0.85):
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(total_vid - 1, int(total_vid * frac)))
            ret, frm = cap.read()
            if not ret:
                continue
            rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
            p_full, _, _, _ = self.detect_landmarks(rgb)
            if p_full is not None and len(p_full) > 0:
                offcenter_dists.append(abs(float(p_full[0].x) - 0.5))
            mid_x = rgb.shape[1] // 2
            p_l, _, _, _ = self.detect_landmarks(rgb[:, :mid_x])
            p_r, _, _, _ = self.detect_landmarks(rgb[:, mid_x:])
            ok_l = p_l is not None and len(p_l) > 12 and min(float(p_l[11].visibility), float(p_l[12].visibility)) > 0.5
            ok_r = p_r is not None and len(p_r) > 12 and min(float(p_r[11].visibility), float(p_r[12].visibility)) > 0.5
            if ok_l and ok_r:
                both_pose += 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        med_off = float(np.median(offcenter_dists)) if offcenter_dists else 0.0
        return both_pose >= 3 and med_off >= 0.10

    @staticmethod
    def _crop_active_signer_frames(frames: List[np.ndarray]) -> List[np.ndarray]:
        """For dual-signer clips, pick the active half (overlapping 54% width) per frame via smoothed motion."""
        n = len(frames)
        if n < 3:
            return frames
        w = frames[0].shape[1]
        cut_l = int(0.54 * w)
        cut_r = int(0.46 * w)
        grays = [cv2.cvtColor(cv2.resize(f, (256, 144)), cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames]
        gw = grays[0].shape[1] // 2
        mot_l = np.zeros(n, dtype=np.float32)
        mot_r = np.zeros(n, dtype=np.float32)
        for i in range(1, n):
            diff = np.abs(grays[i] - grays[i - 1])
            mot_l[i] = float(diff[:, :gw].mean())
            mot_r[i] = float(diff[:, gw:].mean())
        win = np.ones(min(9, n), dtype=np.float32) / float(min(9, n))
        sm_l = np.convolve(mot_l, win, mode="same")
        sm_r = np.convolve(mot_r, win, mode="same")

        cropped: List[np.ndarray] = []
        cur_side = "right" if sm_r[0] >= sm_l[0] else "left"
        for i, f in enumerate(frames):
            # Hysteresis avoids rapid side flipping during pauses
            if cur_side == "left" and sm_r[i] > sm_l[i] * 1.25:
                cur_side = "right"
            elif cur_side == "right" and sm_l[i] > sm_r[i] * 1.25:
                cur_side = "left"
            cropped.append(f[:, :cut_l] if cur_side == "left" else f[:, cut_r:])
        return cropped

    def extract_from_video(self, video_path: str, return_crop_inputs: bool = False) -> Any:
        cap = cv2.VideoCapture(video_path)
        frames = []
        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        step = max(1, round(orig_fps / self.target_fps)) if orig_fps > 0 else 1
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Only run pose+offcenter probe on static-image extractor (safe against VIDEO timestamp state)
        is_dual = False
        if self.running_mode == "IMAGE":
            is_dual = self._detect_dual_signer(cap, frame_w, frame_h)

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

        if is_dual:
            frames = self._crop_active_signer_frames(frames)

        return self.extract_from_frames(frames, return_crop_inputs=return_crop_inputs)

    def output_dim(self) -> int:
        num_pts = len(UPPER_POSE_INDICES) + 21 + 21 + len(FACE_SUBSET)
        coords_dim = num_pts * 3
        return (coords_dim * 2) + 2  # coords + velocity + 2 vis flags

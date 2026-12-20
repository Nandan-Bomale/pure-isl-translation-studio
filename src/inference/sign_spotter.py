import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.features.keypoints import KeypointExtractor
from src.models.sign_classifier import SignActionClassifier
from src.utils import load_config


class SlidingWindowSignSpotter:
    """High-accuracy multi-scale Sliding-Window Sign Spotter with temporal NMS.

    Designed for continuous Indian Sign Language (ISL) sequence recognition:
    - Filters idle/resting frames via hand displacement gates.
    - Evaluates multi-scale temporal windows (16 to 28 frames at 12.5 Hz).
    - Clusters overlapping detections via temporal Non-Maximum Suppression (NMS).
    - Handles isolated 1-sign clips and continuous multi-sentence signing seamlessly.
    """

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        checkpoint_path: str = "checkpoints/best_include_cls.pt",
        device: Optional[torch.device] = None,
    ):
        if cfg is None:
            cfg = load_config("configs/include_v2.yaml")
        self.cfg = cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[SignSpotter] Loading classifier from {checkpoint_path}...")
        ck = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.class_names = list(ck["class_names"])
        self.num_classes = len(self.class_names)

        s_dims = ck.get("stream_dims")
        if s_dims is None:
            sd = ck["model_state_dict"]
            s_dims = {s: int(sd[f"proj.{s}.0.weight"].shape[1]) for s in ck["cfg"]["model"]["streams"]}

        self.model = SignActionClassifier(
            cfg=ck["cfg"],
            class_names=self.class_names,
            stream_dims=s_dims,
            stem_strides=ck.get("stem_strides"),
        ).to(self.device)
        self.model.load_state_dict(ck["model_state_dict"])
        self.model.eval()

        self.ke = KeypointExtractor(cfg, running_mode="IMAGE")
        print(f"[SignSpotter] Ready with {self.num_classes} classes on {self.device}.")

    @torch.no_grad()
    def spot_signs_from_features(
        self,
        k: np.ndarray,
        fps: float = 12.5,
        min_conf: float = 0.40,
        win_lens: Tuple[int, ...] = (16, 20, 24),
        stride: int = 4,
    ) -> List[Dict[str, Any]]:
        """Spot discrete signs in continuous 12.5 Hz Stream K features.

        Returns list of detections: [{'start_s': float, 'end_s': float, 'label': str, 'conf': float}]
        """
        n_frames = len(k)
        if n_frames < 6:
            return []

        # If clip is short (under ~3.5 seconds / 45 frames), classify the entire clip directly
        if n_frames <= 45:
            kt = torch.from_numpy(k.astype(np.float32)).unsqueeze(0).to(self.device)
            mk = torch.ones((1, n_frames), dtype=torch.bool, device=self.device)
            logits, _ = self.model({"K": kt}, mask=mk)
            probs = F.softmax(logits[0], dim=-1)
            top1_idx = int(torch.argmax(probs).item())
            top1_conf = float(probs[top1_idx].item())
            top2_conf = float(probs[torch.topk(probs, 2).indices[1]].item()) if len(probs) > 1 else 0.0
            if top1_conf < min_conf or (top1_conf - top2_conf) < 0.12:
                return []
            top3_idx = torch.topk(probs, min(3, len(probs))).indices.tolist()
            top3_val = torch.topk(probs, min(3, len(probs))).values.tolist()
            top3 = [{"label": self.class_names[i], "conf": float(v)} for i, v in zip(top3_idx, top3_val)]
            return [{
                "start_s": 0.0,
                "end_s": round(n_frames / fps, 2),
                "label": self.class_names[top1_idx],
                "conf": round(top1_conf, 4),
                "top3": top3,
            }]

        # Check hand motion activity per frame to reject idle still spans
        hand_pts = k[:, 27:153].reshape(n_frames, 42, 3)
        vis = k[:, 540:542] if k.shape[-1] >= 542 else np.ones((n_frames, 2))
        # Wrists: pose landmark 15 (left) and 16 (right)
        lw_y = k[:, 15 * 3 + 1] if k.shape[-1] >= 51 else np.ones(n_frames)
        rw_y = k[:, 16 * 3 + 1] if k.shape[-1] >= 51 else np.ones(n_frames)
        min_w_y = np.minimum(lw_y, rw_y)

        candidates: List[Dict[str, Any]] = []

        for w_len in win_lens:
            for start in range(0, n_frames - w_len + 1, stride):
                end = start + w_len
                sub_k = k[start:end]
                sub_vis = vis[start:end]
                sub_pts = hand_pts[start:end]

                # Signing space gate: at least one wrist must be raised into active signing space (y <= 0.80)
                if float(min_w_y[start:end].min()) > 0.80:
                    continue

                # Displacement gate: at least one hand must be moving/signing
                lh_act = float(np.ptp(sub_pts[:, :21, :2], axis=0).max()) if (sub_vis[:, 0] > 0.4).any() else 0.0
                rh_act = float(np.ptp(sub_pts[:, 21:, :2], axis=0).max()) if (sub_vis[:, 1] > 0.4).any() else 0.0
                if max(lh_act, rh_act) < 0.09:
                    continue

                kt = torch.from_numpy(sub_k.astype(np.float32)).unsqueeze(0).to(self.device)
                mk = torch.ones((1, w_len), dtype=torch.bool, device=self.device)
                logits, _ = self.model({"K": kt}, mask=mk)
                probs = F.softmax(logits[0], dim=-1)

                top1_idx = int(torch.argmax(probs).item())
                top1_conf = float(probs[top1_idx].item())

                top2_conf = float(probs[torch.topk(probs, 2).indices[1]].item()) if len(probs) > 1 else 0.0
                margin = top1_conf - top2_conf
                p_np = probs.cpu().numpy()
                norm_ent = float(-np.sum(p_np * np.log(np.clip(p_np, 1e-8, 1.0))) / np.log(max(len(p_np), 2)))

                # Strict apex & margin gate: genuine signs have sharp top-1 margin and focused probability
                if top1_conf >= min_conf and margin >= 0.22 and norm_ent <= 0.58:
                    candidates.append({
                        "start_f": start,
                        "end_f": end,
                        "start_s": round(start / fps, 2),
                        "end_s": round(end / fps, 2),
                        "label": self.class_names[top1_idx],
                        "conf": top1_conf,
                    })

        if not candidates:
            # Check if entire sequence has a confident, focused sign
            kt = torch.from_numpy(k.astype(np.float32)).unsqueeze(0).to(self.device)
            mk = torch.ones((1, n_frames), dtype=torch.bool, device=self.device)
            logits, _ = self.model({"K": kt}, mask=mk)
            probs = F.softmax(logits[0], dim=-1)
            top1_idx = int(torch.argmax(probs).item())
            top1_conf = float(probs[top1_idx].item())
            top2_conf = float(probs[torch.topk(probs, 2).indices[1]].item()) if len(probs) > 1 else 0.0
            if top1_conf >= min_conf and (top1_conf - top2_conf) >= 0.15:
                return [{
                    "start_s": 0.0,
                    "end_s": round(n_frames / fps, 2),
                    "label": self.class_names[top1_idx],
                    "conf": round(top1_conf, 4),
                }]
            return []

        # Temporal Non-Maximum Suppression (NMS) over candidates
        candidates.sort(key=lambda c: c["conf"], reverse=True)
        accepted: List[Dict[str, Any]] = []

        for cand in candidates:
            overlap = False
            cand_dur = cand["end_s"] - cand["start_s"]
            cand_mid = (cand["start_s"] + cand["end_s"]) / 2.0

            for acc in accepted:
                acc_dur = acc["end_s"] - acc["start_s"]
                acc_mid = (acc["start_s"] + acc["end_s"]) / 2.0
                inter_s = max(cand["start_s"], acc["start_s"])
                inter_e = min(cand["end_s"], acc["end_s"])
                inter_len = max(0.0, inter_e - inter_s)

                # If temporal overlap (>= 20% of either span) or centers within 1.15s
                if inter_len > 0.20 * min(cand_dur, acc_dur) or abs(cand_mid - acc_mid) < 1.15:
                    overlap = True
                    break

            if not overlap:
                accepted.append(cand)

        # Sort chronologically by start time
        accepted.sort(key=lambda c: c["start_s"])

        # Merge adjacent duplicate labels
        merged: List[Dict[str, Any]] = []
        for det in accepted:
            if merged and merged[-1]["label"] == det["label"] and (det["start_s"] - merged[-1]["end_s"]) <= 1.2:
                merged[-1]["end_s"] = max(merged[-1]["end_s"], det["end_s"])
                merged[-1]["conf"] = max(merged[-1]["conf"], det["conf"])
            else:
                merged.append(det)

        if len(merged) >= 2:
            # Filter transitional downward hand-drop artifacts ('it') unless extremely confident (>= 0.95)
            filtered = [d for d in merged if d["label"] != "it" or d["conf"] >= 0.95]
            if filtered:
                merged = filtered

        return merged

    def spot_signs_from_video(
        self,
        video_path: str,
        min_conf: float = 0.40,
    ) -> Tuple[List[Dict[str, Any]], np.ndarray]:
        """Extract keypoints and spot signs from video file."""
        k = self.ke.extract_from_video(video_path)
        detections = self.spot_signs_from_features(k, fps=12.5, min_conf=min_conf)
        return detections, k

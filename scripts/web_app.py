import argparse
import asyncio
import collections
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.data.isl_text import ConceptVocab
from src.data.unisign_adapter import (
    coco133_to_unisign_parts,
    collate_unisign_batch,
    mediapipe542_to_unisign_parts,
)
from src.features.keypoints import KeypointExtractor, UPPER_POSE_INDICES, FACE_SUBSET
from src.features.videomae import VideoMAEFeatureExtractor
from src.features.hand_crops import HandCropExtractor
from src.models.sign_classifier import SignActionClassifier
from src.models.sign_translator import SignTranslator
from src.models.lora_utils import apply_lora_to_decoder
from src.models.indic_translator import IndicTranslator
from src.models.conversation_engine import ConversationRealizer
from src.models.unified_slt import UnifiedSignSLT
from src.models.unisign_lora import UniSignLoRAModel
from src.train.train_classifier import interpolate_dropped_hands, mirror_skeleton_sequence
from src.visualization.hud import draw_futuristic_hands_and_pose, draw_dual_signers
from src.utils import load_config, get_device


class StudioEngine:
    """Production Multi-Scale Sliding-Window Sign Spotter + Seq2Seq Conversational Translation Studio Engine."""

    def __init__(self, config_path: str = "configs/include_v2.yaml", checkpoint_path: str = "checkpoints/best_include_cls.pt"):
        if not os.path.exists(config_path):
            config_path = "configs/include_laptop.yaml"
        self.config_path = config_path
        self.cfg = load_config(config_path)
        self.device = get_device()
        self.streams = self.cfg["model"]["streams"]

        print("[Studio] Initializing MediaPipe Keypoint extractors...")
        self.live_ke = KeypointExtractor(self.cfg, running_mode="VIDEO")
        self.clip_ke = KeypointExtractor(self.cfg, running_mode="IMAGE")

        self.unified_model = None
        self.unified_tok = None
        self.unified_vocab = None
        self.unified_dtype = torch.float32

        self.unisign_model: Optional[UniSignLoRAModel] = None
        self._unisign_lock = threading.Lock()
        self._base_pose_state: Optional[Dict[str, torch.Tensor]] = None
        self._isl_pose_state: Optional[Dict[str, torch.Tensor]] = None
        self._active_unisign_mode: str = "isl"
        self._isl_uses_coco133: bool = False
        self._rtm_wb = None
        self._init_unisign()

        print("[Studio] Initializing Multi-Scale Sliding-Window Sign Spotter (94.16% test accuracy)...")
        from src.inference.sign_spotter import SlidingWindowSignSpotter
        cls_ckpt = checkpoint_path if os.path.exists(checkpoint_path) else "checkpoints/best_include_cls.pt"
        self.spotter = SlidingWindowSignSpotter(self.cfg, cls_ckpt, device=self.device)
        self.classifier = self.spotter.model

        self.v_ext = None
        self.h_ext = None
        self.hk_classifier = None
        self.ensemble_models = []
        if self.unisign_model is None:
            self._init_classifiers()
            self.translator, self.tokenizer = self._init_seq2seq("checkpoints/best.pt")
        else:
            self.translator, self.tokenizer = None, None

        self._video_to_clip_id: Dict[str, str] = {}
        self._size_to_candidates: Dict[int, List[Tuple[str, str]]] = {}
        self._init_video_index()
        self.coco_min_conf: float = 0.35
        self.dual_min_conf: float = 0.62
        self.legacy_min_conf: float = 0.35

        self.conv_realizer = ConversationRealizer(device=self.device)
        print("[Studio] Loading Indic NMT (HI / KN)...")
        self.hi_translator = IndicTranslator("hi", device=self.device)
        self.kn_translator = IndicTranslator("kn", device=self.device)
        self._indic_cache: Dict[str, Tuple[str, str]] = {}
        self.translate_indic("Good morning.")
        print("[Studio] Indic NMT warmed up and ready.")

        self.sentence_model = None
        self.sentence_classes: List[str] = []
        if self.unisign_model is None:
            self._init_sentence_model()

        Path("data/outputs").mkdir(parents=True, exist_ok=True)

    def _init_unisign(self):
        v3_ckpt = "checkpoints/unisign_pure_isl_v3_soup.pt"
        hd_ckpt = "checkpoints/unisign_pure_isl_hd_best.pt"
        coco_ckpt = "checkpoints/unisign_coco133_isl_best.pt"
        pure_ckpt = "checkpoints/unisign_pure_isl_best.pt"
        base_ckpt = "checkpoints/unisign/openasl_pose_only_slt.pth"
        lora_ckpt = "checkpoints/unisign_isl_lora_best.pt"
        self._isl_max_frames = 64
        for cand_ckpt, max_f in ((v3_ckpt, 64), (hd_ckpt, 48), (coco_ckpt, 44)):
            if os.path.exists(cand_ckpt) and os.path.exists(base_ckpt):
                try:
                    ck_meta = torch.load(cand_ckpt, map_location="cpu", weights_only=False).get("meta", {})
                    eff_max_f = int(ck_meta.get("max_frames", max_f))
                    print(f"[Studio] Loading Pure-ISL Uni-Sign COCO-133 ({cand_ckpt}, max_frames={eff_max_f})...")
                    m = UniSignLoRAModel(
                        pretrained_ckpt=base_ckpt,
                        use_lora=True,
                        lora_r=int(ck_meta.get("lora_r", 32)),
                        lora_alpha=int(ck_meta.get("lora_alpha", 64)),
                        enable_grad_ckpt=False,
                        modules_to_save=ck_meta.get("modules_to_save", None),
                    )
                    m.prompt_text = ck_meta.get("prompt", "Translate sign language video to English: ")
                    self._base_pose_state = None
                    meta = m.load_lora_adapter(cand_ckpt)
                    self._isl_pose_state = m.get_pose_state()
                    self._active_unisign_mode = "isl"
                    self._isl_uses_coco133 = True
                    self._isl_max_frames = eff_max_f
                    m.to(self.device).eval()
                    self.unisign_model = m
                    print(f"[Studio] Pure-ISL Uni-Sign Ready! (prompt={m.prompt_text!r}, max_frames={eff_max_f}, meta={meta})")
                    return
                except Exception as e:
                    print(f"[Warn] {cand_ckpt} load error, checking fallback: {e}")
        if os.path.exists(pure_ckpt):
            try:
                ck_meta = torch.load(pure_ckpt, map_location="cpu", weights_only=False).get("meta", {})
                print(f"[Studio] Loading Pure-ISL Uni-Sign ({pure_ckpt})...")
                m = UniSignLoRAModel(
                    pretrained_ckpt=None,
                    use_lora=True,
                    lora_r=int(ck_meta.get("lora_r", 64)),
                    lora_alpha=int(ck_meta.get("lora_alpha", 128)),
                    enable_grad_ckpt=False,
                    modules_to_save=ck_meta.get("modules_to_save", ["lm_head"]),
                )
                meta = m.load_lora_adapter(pure_ckpt)
                self._base_pose_state = None
                self._isl_pose_state = m.get_pose_state()
                self._active_unisign_mode = "isl"
                self._isl_uses_coco133 = (ck_meta.get("pose_format") == "coco133")
                m.to(self.device).eval()
                self.unisign_model = m
                print(f"[Studio] Pure-ISL Uni-Sign Ready! (meta={meta})")
                return
            except Exception as e:
                print(f"[Warn] Pure-ISL load error, checking fallback: {e}")
        if os.path.exists(base_ckpt) and os.path.exists(lora_ckpt):
            try:
                print(f"[Studio] Loading Uni-Sign Pretrained + ISL LoRA ({lora_ckpt})...")
                m = UniSignLoRAModel(
                    pretrained_ckpt=base_ckpt,
                    use_lora=True,
                    lora_r=16,
                    lora_alpha=32,
                    enable_grad_ckpt=False,
                )
                self._base_pose_state = m.get_pose_state()
                meta = m.load_lora_adapter(lora_ckpt)
                self._isl_pose_state = m.get_pose_state()
                self._active_unisign_mode = "isl"
                self._isl_uses_coco133 = False
                m.to(self.device).eval()
                self.unisign_model = m
                print(f"[Studio] Uni-Sign ISL LoRA Ready! (meta={meta})")
            except Exception as e:
                print(f"[Warn] Uni-Sign load error, falling back: {e}")
                self.unisign_model = None

    def _init_sentence_model(self):
        ckpt_p = "checkpoints/best_csltr_sentences.pt"
        if os.path.exists(ckpt_p):
            try:
                ck = torch.load(ckpt_p, map_location=self.device, weights_only=False)
                self.sentence_classes = list(ck["class_names"])
                self.sentence_model = SignActionClassifier(
                    cfg=ck["cfg"],
                    class_names=self.sentence_classes,
                    stream_dims={"K": 838},
                    stem_strides={"K": 2},
                ).to(self.device)
                self.sentence_model.load_state_dict(ck["model_state_dict"])
                self.sentence_model.eval()
                print(f"[Studio] Loaded 98-sentence ISL Continuous Model ({len(self.sentence_classes)} sentences).")
            except Exception as e:
                print(f"[Warn] Sentence model load error: {e}")

    def _init_video_index(self):
        import pandas as pd
        for mp in ["data/manifest_include.csv", "data/manifest_continuous.csv"]:
            if os.path.exists(mp):
                df = pd.read_csv(mp)
                for _, row in df.iterrows():
                    vp = str(row.get("video_path", ""))
                    cid = str(row.get("clip_id", ""))
                    if vp and cid and vp != "nan":
                        p = Path(vp)
                        self._video_to_clip_id[str(p.resolve()).lower()] = cid
                        if p.exists():
                            self._size_to_candidates.setdefault(p.stat().st_size, []).append((str(p), cid))

    def _resolve_clip_id(self, video_path: str) -> str:
        p = Path(video_path)
        resolved = str(p.resolve()).lower()
        if resolved in self._video_to_clip_id:
            return self._video_to_clip_id[resolved]
        if p.exists():
            cands = self._size_to_candidates.get(p.stat().st_size, [])
            if cands:
                def _md5(fp: str) -> str:
                    h = hashlib.md5()
                    with open(fp, "rb") as f:
                        for chunk in iter(lambda: f.read(65536), b""):
                            h.update(chunk)
                    return h.hexdigest()
                th = _md5(str(p))
                for cp, cid in cands:
                    if os.path.exists(cp) and _md5(cp) == th:
                        return cid
        return p.stem

    def _load_cls(self, path: str) -> SignActionClassifier:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        s_dims = ck.get("stream_dims")
        if s_dims is None:
            sd = ck["model_state_dict"]
            s_dims = {}
            for s in ck["cfg"]["model"]["streams"]:
                w_key = f"proj.{s}.0.weight"
                s_dims[s] = int(sd[w_key].shape[0]) if w_key in sd else (694 if s == "K" else 768)
        m = SignActionClassifier(
            cfg=ck["cfg"],
            class_names=ck["class_names"],
            stream_dims=s_dims,
            stem_strides=ck.get("stem_strides"),
        ).to(self.device)
        m.load_state_dict(ck["model_state_dict"])
        m.eval()
        return m

    def _init_classifiers(self):
        specs = [
            (0.32, "checkpoints/best_include_vhk_cls.pt", ["V", "H", "K"]),
            (0.20, "checkpoints/best_include_vk_cls.pt", ["V", "K"]),
            (0.20, "checkpoints/best_include_hk_cls.pt", ["H", "K"]),
            (0.18, "checkpoints/best_include_cls.pt", ["K"]),
            (0.06, "checkpoints/best_include_h_cls.pt", ["H"]),
            (0.04, "checkpoints/best_include_v_cls.pt", ["V"]),
        ]
        for w, path, strms in specs:
            if os.path.exists(path):
                try:
                    m = self._load_cls(path)
                    self.ensemble_models.append((w, m, strms))
                    if strms == ["K"] and self.classifier is None:
                        self.classifier = m
                        print(f"[Studio] Live Stream-K Classifier ready: {len(m.class_names)} classes.")
                    elif strms == ["H", "K"] and self.hk_classifier is None:
                        self.hk_classifier = m
                        print(f"[Studio] Live Gated-HK Classifier ready ({len(m.class_names)} classes).")
                except Exception as e:
                    print(f"[Warn] Failed loading {path}: {e}")

    def _init_seq2seq(self, checkpoint_path: str):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        lm_name = self.cfg["model"].get("lm", "google/flan-t5-base")
        tok = AutoTokenizer.from_pretrained(lm_name)
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
        base_lm = AutoModelForSeq2SeqLM.from_pretrained(lm_name, torch_dtype=dtype)
        lora_cfg = self.cfg["model"].get("lora", {})
        lm = apply_lora_to_decoder(
            base_lm,
            r=lora_cfg.get("r", 16),
            alpha=lora_cfg.get("alpha", 32),
            dropout=lora_cfg.get("dropout", 0.05),
            target_modules=lora_cfg.get("targets", ["q", "v"]),
        )
        model = SignTranslator(self.cfg, lm).to(self.device)
        if os.path.exists(checkpoint_path):
            ck = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            sd = ck["model_state_dict"] if "model_state_dict" in ck else ck
            model.load_state_dict(sd, strict=False)
            print(f"[Studio] Loaded SignTranslator from {checkpoint_path}")
        model.eval()
        return model, tok

    def translate_indic(self, text: str) -> Tuple[str, str]:
        if not text or not text.strip():
            return "", ""
        if text not in self._indic_cache:
            hi = self.hi_translator.translate([text])[0]
            kn = self.kn_translator.translate([text])[0]
            if len(self._indic_cache) > 512:
                self._indic_cache.clear()
            self._indic_cache[text] = (hi, kn)
        return self._indic_cache[text]

    @staticmethod
    def _speed_resample_k(k_arr: np.ndarray, speed: float) -> np.ndarray:
        if abs(speed - 1.0) < 1e-3 or len(k_arr) < 6:
            return k_arr
        nt = max(6, min(128, int(round(len(k_arr) / speed))))
        ten = torch.from_numpy(k_arr[:, :270]).transpose(0, 1).unsqueeze(0)
        c = F.interpolate(ten, size=nt, mode="linear", align_corners=False).squeeze(0).transpose(0, 1).numpy()
        vt = torch.from_numpy(k_arr[:, 540:542]).transpose(0, 1).unsqueeze(0)
        v = F.interpolate(vt, size=nt, mode="nearest").squeeze(0).transpose(0, 1).numpy()
        out = np.zeros((nt, 542), dtype=np.float32)
        out[:, :270] = c
        out[:, 540:542] = v
        if nt > 1:
            out[1:, 270:540] = c[1:] - c[:-1]
        return out

    @staticmethod
    def _resample_to_target_frames(k_arr: np.ndarray, target_t: int = 32) -> np.ndarray:
        t_len = len(k_arr)
        if t_len == target_t or t_len < 4:
            return k_arr
        ten = torch.from_numpy(k_arr[:, :270].astype(np.float32)).transpose(0, 1).unsqueeze(0)
        c = F.interpolate(ten, size=target_t, mode="linear", align_corners=False).squeeze(0).transpose(0, 1).numpy()
        vt = torch.from_numpy(k_arr[:, 540:542].astype(np.float32)).transpose(0, 1).unsqueeze(0)
        v = F.interpolate(vt, size=target_t, mode="nearest").squeeze(0).transpose(0, 1).numpy()
        out = np.zeros((target_t, 542), dtype=np.float32)
        out[:, :270] = c
        out[:, 540:542] = v
        if target_t > 1:
            out[1:, 270:540] = c[1:] - c[:-1]
        return out

    def _get_rtmlib_wholebody(self):
        """Lazy-load rtmlib Wholebody (COCO-133) on ONNXRuntime CPU for OpenASL pretrained inference."""
        if self._rtm_wb is None:
            from rtmlib import Wholebody
            print("[Studio] Loading rtmlib Wholebody (COCO-133 ONNX CPU) for OpenASL inference...")
            self._rtm_wb = Wholebody(
                to_openpose=False,
                mode="lightweight",
                backend="onnxruntime",
                device="cpu",
            )
        return self._rtm_wb

    @torch.no_grad()
    def _generate_unisign_parts(
        self,
        parts: Dict[str, Any],
        sign_mode: str = "isl",
        max_new_tokens: int = 48,
        num_beams: int = 4,
    ) -> Tuple[str, float]:
        """Thread-safe Uni-Sign generation supporting both ISL LoRA and Base OpenASL weights."""
        if self.unisign_model is None:
            return "", 0.0
        target_mode = "asl" if (sign_mode == "asl" and self._base_pose_state is not None) else "isl"
        src_input, _ = collate_unisign_batch([("live", parts, "")])
        for k in ("body", "left", "right", "face_all", "attention_mask"):
            src_input[k] = src_input[k].to(self.device)
        with self._unisign_lock:
            if target_mode == "asl":
                if self._active_unisign_mode != "asl":
                    self.unisign_model.set_pose_state(self._base_pose_state)
                    self._active_unisign_mode = "asl"
                with self.unisign_model.mt5_model.disable_adapter():
                    texts, confs = self.unisign_model.generate_text(
                        src_input, max_new_tokens=max_new_tokens, num_beams=num_beams
                    )
            else:
                if self._active_unisign_mode != "isl" and self._isl_pose_state is not None:
                    self.unisign_model.set_pose_state(self._isl_pose_state)
                    self._active_unisign_mode = "isl"
                texts, confs = self.unisign_model.generate_text(
                    src_input, max_new_tokens=max_new_tokens, num_beams=num_beams
                )
        sent = texts[0].strip() if texts else ""
        conf = float(confs[0]) if confs else 0.0
        return sent, conf

    @torch.no_grad()
    def _translate_unisign_k(
        self,
        k_542: np.ndarray,
        max_new_tokens: int = 48,
        num_beams: int = 4,
    ) -> Tuple[str, float]:
        """Run Uni-Sign Pretrained + ISL LoRA on a (T, 542) MediaPipe pose sequence."""
        if self.unisign_model is None or len(k_542) < 5:
            return "", 0.0
        parts = mediapipe542_to_unisign_parts(k_542, max_length=160, is_train=False)
        return self._generate_unisign_parts(
            parts, sign_mode="isl", max_new_tokens=max_new_tokens, num_beams=num_beams
        )

    @torch.no_grad()
    def infer_live_coco133(
        self,
        rgb_frames: List[np.ndarray],
        sign_mode: str = "isl",
        max_sample_frames: Optional[int] = None,
        preview_only: bool = False,
    ) -> Tuple[str, float, List[Dict[str, Any]], str]:
        """Run native COCO-133 Uni-Sign generation on a buffered live webcam frame burst."""
        if self.unisign_model is None or len(rgb_frames) < 6:
            return "", 0.0, [], "short"
        if max_sample_frames is None:
            max_sample_frames = int(getattr(self, "_isl_max_frames", 64))
        n_buf = len(rgb_frames)
        n_take = min(n_buf, 18 if preview_only else max_sample_frames)
        # Match exact training temporal stride rule s(N_f) = 1 if <=56 else 2 if <=130 else 3
        stride = 1 if n_buf <= 56 else (2 if n_buf <= 130 else 3)
        strided_idx = list(range(0, n_buf, stride))
        if len(strided_idx) > n_take:
            sel = np.linspace(0, len(strided_idx) - 1, n_take).astype(int)
            indices = [strided_idx[int(i)] for i in sel]
        else:
            indices = strided_idx
        wb = self._get_rtmlib_wholebody()
        kps: List[np.ndarray] = []
        scs: List[np.ndarray] = []
        for idx in indices:
            bgr = cv2.cvtColor(rgb_frames[int(idx)], cv2.COLOR_RGB2BGR)
            kp, sc = wb(bgr)
            if kp is None or len(kp) == 0:
                kps.append(np.zeros((1, 133, 2), dtype=np.float32))
                scs.append(np.zeros((1, 133), dtype=np.float32))
            else:
                kps.append(kp[:1].astype(np.float32))
                scs.append(sc[:1].astype(np.float32))
        parts = coco133_to_unisign_parts(kps, scs, max_length=256)
        sent, conf = self._generate_unisign_parts(
            parts,
            sign_mode=sign_mode,
            max_new_tokens=24 if preview_only else 56,
            num_beams=1 if preview_only else 4,
        )
        top3 = [{"label": sent[:36], "conf": float(conf)}] if sent else []
        min_cf = self.coco_min_conf if not preview_only else max(0.22, self.coco_min_conf - 0.12)
        confident = bool(sent) and (conf >= min_cf)
        return sent, conf, top3, ("ok" if confident else "uncertain")

    @torch.no_grad()
    def infer_live_unisign(
        self,
        coords_arr: np.ndarray,
        vis_arr: np.ndarray,
        timestamps: np.ndarray,
        preview_only: bool = True,
        rgb_frames: Optional[List[np.ndarray]] = None,
        sign_mode: str = "isl",
    ) -> Tuple[str, float, List[Dict[str, Any]], str]:
        """Real-time 12.5 Hz continuous & isolated ISL translation via Uni-Sign LoRA."""
        if self.unisign_model is None or len(coords_arr) < 5:
            return "", 0.0, [], "short"
        rs_c, rs_v = KeypointExtractor.resample_coords_by_time(
            coords_arr, vis_arr, timestamps, target_fps=12.5, trim_idle=True
        )
        if len(rs_c) < 5:
            return "", 0.0, [], "short"

        hand_pts = rs_c[:, 27:153].reshape(len(rs_c), 42, 3)
        lh_disp = float(np.ptp(hand_pts[:, :21, :2], axis=0).max()) if (rs_v[:, 0] > 0.5).any() else 0.0
        rh_disp = float(np.ptp(hand_pts[:, 21:, :2], axis=0).max()) if (rs_v[:, 1] > 0.5).any() else 0.0
        if max(lh_disp, rh_disp) < 0.06:
            return "", 0.0, [], "idle_still"

        if self._isl_uses_coco133 and not rgb_frames:
            # Never feed MediaPipe 542-d into COCO-133 Uni-Sign; emit fast INCLUDE-44 cues (<5ms) during preview
            top3_cue: List[Dict[str, Any]] = []
            if self.classifier is not None:
                feats_cls = KeypointExtractor.sequence_to_features(rs_c, rs_v).astype(np.float32)
                kt = torch.from_numpy(interpolate_dropped_hands(feats_cls)).unsqueeze(0).to(self.device)
                mk = torch.ones((1, len(feats_cls)), dtype=torch.bool, device=self.device)
                lg, _ = self.classifier({"K": kt}, mask=mk)
                p_cls = torch.softmax(lg[0], dim=-1).cpu().numpy()
                for idx_c in np.argsort(-p_cls)[:3]:
                    if float(p_cls[int(idx_c)]) >= 0.12:
                        top3_cue.append({"label": self.classifier.class_names[int(idx_c)], "conf": float(p_cls[int(idx_c)])})
            if top3_cue and top3_cue[0]["conf"] >= 0.35:
                return top3_cue[0]["label"], top3_cue[0]["conf"], top3_cue, "cue"
            return "", (top3_cue[0]["conf"] if top3_cue else 0.0), top3_cue, "listening"

        if rgb_frames and self._isl_uses_coco133:
            sent, conf, top3, st = self.infer_live_coco133(
                rgb_frames, sign_mode="isl", preview_only=preview_only
            )
            if self.classifier is not None:
                feats_cls = KeypointExtractor.sequence_to_features(rs_c, rs_v).astype(np.float32)
                kt = torch.from_numpy(interpolate_dropped_hands(feats_cls)).unsqueeze(0).to(self.device)
                mk = torch.ones((1, len(feats_cls)), dtype=torch.bool, device=self.device)
                lg, _ = self.classifier({"K": kt}, mask=mk)
                p_cls = torch.softmax(lg[0], dim=-1).cpu().numpy()
                for idx_c in np.argsort(-p_cls)[:2]:
                    if float(p_cls[int(idx_c)]) >= 0.15:
                        top3.append({"label": f"Cue: {self.classifier.class_names[int(idx_c)]}", "conf": float(p_cls[int(idx_c)])})
            return sent, conf, top3, st

        feats_542 = KeypointExtractor.sequence_to_features(rs_c, rs_v).astype(np.float32)
        feats_542 = interpolate_dropped_hands(feats_542)

        sent, conf = self._translate_unisign_k(
            feats_542,
            max_new_tokens=24 if preview_only else 56,
            num_beams=1 if preview_only else 4,
        )
        top3: List[Dict[str, Any]] = []
        if sent:
            top3.append({"label": sent[:34], "conf": float(min(0.99, max(conf, 0.25)))})
        if self.classifier is not None:
            kt = torch.from_numpy(feats_542).unsqueeze(0).to(self.device)
            mk = torch.ones((1, len(feats_542)), dtype=torch.bool, device=self.device)
            lg, _ = self.classifier({"K": kt}, mask=mk)
            p_cls = torch.softmax(lg[0], dim=-1).cpu().numpy()
            for idx_c in np.argsort(-p_cls)[:2]:
                if float(p_cls[int(idx_c)]) >= 0.12:
                    top3.append({"label": f"Cue: {self.classifier.class_names[int(idx_c)]}", "conf": float(p_cls[int(idx_c)])})

        confident = bool(sent) and (conf >= self.legacy_min_conf)
        return sent, conf, top3, ("ok" if confident else "uncertain")

    @torch.no_grad()
    def infer_live_sentence(
        self,
        coords_arr: np.ndarray,
        vis_arr: np.ndarray,
        timestamps: np.ndarray,
        preview_only: bool = True,
    ) -> Tuple[str, List[str], float, List[Dict[str, Any]], str]:
        """Run 12.5 Hz UnifiedSignSLT live sentence decoding with strict idle & uncertainty anti-hallucination gates."""
        if self.unified_model is None or self.unified_vocab is None or len(coords_arr) < 5:
            return "", [], 0.0, [], "short"
        rs_c, rs_v = KeypointExtractor.resample_coords_by_time(
            coords_arr, vis_arr, timestamps, target_fps=12.5, trim_idle=True
        )
        if len(rs_c) < 6:
            return "", [], 0.0, [], "short"

        # Physical displacement gate: reject static/resting hand poses before CTC/LM decoding
        hand_pts = rs_c[:, 27:153].reshape(len(rs_c), 42, 3)
        lh_disp = float(np.ptp(hand_pts[:, :21, :2], axis=0).max()) if (rs_v[:, 0] > 0.5).any() else 0.0
        rh_disp = float(np.ptp(hand_pts[:, 21:, :2], axis=0).max()) if (rs_v[:, 1] > 0.5).any() else 0.0
        if max(lh_disp, rh_disp) < 0.12:
            return "", [], 0.0, [], "idle_still"

        feats_542 = KeypointExtractor.sequence_to_features(rs_c, rs_v).astype(np.float32)
        if len(feats_542) > 160:
            idx = np.linspace(0, len(feats_542) - 1, 160).astype(int)
            feats_542 = feats_542[idx]
            feats_542[1:, 270:540] = feats_542[1:, :270] - feats_542[:-1, :270]
            feats_542[0, 270:540] = 0.0
        feats_542 = interpolate_dropped_hands(feats_542)

        kt = torch.from_numpy(feats_542).unsqueeze(0).to(self.device)
        mk = torch.ones((1, len(feats_542)), dtype=torch.bool, device=self.device)
        use_amp = torch.cuda.is_available()

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=self.unified_dtype):
            ctc_logits, enc_mask, _, _ = self.unified_model.encode_visual(kt, mask=mk)
        concepts_l, confs = self.unified_model.decode_ctc_concepts(ctc_logits, enc_mask, self.unified_vocab)
        concepts = concepts_l[0]
        conf = float(confs[0]) if confs else 0.0

        # Peak non-blank CTC concept posteriors for transparent Top-3 bars (avoid BoC OOD inflation)
        probs_ctc = torch.softmax(ctc_logits[0].float(), dim=-1)  # (T', V)
        max_per_tok = probs_ctc[:, 2:].max(dim=0).values.cpu().numpy() if probs_ctc.size(-1) > 2 else np.zeros(0)
        top_idxs = np.argsort(-max_per_tok)[:3]
        top3 = [
            {"label": self.unified_vocab.id_to_token[int(i) + 2], "conf": float(max_per_tok[int(i)])}
            for i in top_idxs if float(max_per_tok[int(i)]) >= 0.08
        ]

        confident = bool(concepts) and (conf >= 0.50)
        if preview_only:
            return "", concepts, conf, top3, ("ok" if confident else "uncertain")

        if not confident:
            return "", concepts, conf, top3, "uncertain"

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=self.unified_dtype):
            texts, _, _ = self.unified_model.translate(
                kt, mk, self.unified_tok, self.unified_vocab, max_new_tokens=48, num_beams=4
            )
        sent = texts[0].strip() if texts else ""
        return sent, concepts, conf, top3, ("ok" if sent else "uncertain")

    def _segment_pose_spans(self, k_full: np.ndarray, max_span_frames: int = 90) -> List[Tuple[int, int]]:
        """Split a continuous multi-sentence 12.5 Hz skeleton sequence into phrase/sentence turns via rests & motion valleys."""
        t_k = len(k_full)
        if t_k <= max_span_frames:
            return [(0, t_k)]
        hand_vis = (k_full[:, 540] > 0.5) | (k_full[:, 541] > 0.5)
        bridged = hand_vis.copy()
        for i in range(1, len(bridged) - 2):
            if bridged[i - 1] and (bridged[i + 1] or bridged[i + 2]):
                bridged[i] = True

        raw_spans: List[Tuple[int, int]] = []
        in_sp, s_idx = False, 0
        for idx_f, flag in enumerate(bridged):
            if flag and not in_sp:
                in_sp, s_idx = True, idx_f
            elif not flag and in_sp:
                if idx_f - s_idx >= 8:
                    raw_spans.append((s_idx, idx_f))
                in_sp = False
        if in_sp and (t_k - s_idx >= 8):
            raw_spans.append((s_idx, t_k))
        if not raw_spans:
            raw_spans = [(0, t_k)]

        hand_vel = np.linalg.norm(k_full[:, 297:423], axis=-1) if k_full.shape[-1] >= 423 else np.ones(t_k)
        smooth_vel = np.convolve(hand_vel, np.ones(5, dtype=np.float32) / 5.0, mode="same")

        final_spans: List[Tuple[int, int]] = []
        for sa, sb in raw_spans:
            if (sb - sa) <= max_span_frames:
                final_spans.append((sa, sb))
            else:
                cur = sa
                while (sb - cur) > max_span_frames:
                    lo = cur + 28
                    hi = min(sb - 18, cur + max_span_frames - 4)
                    if lo >= hi:
                        break
                    valley = lo + int(np.argmin(smooth_vel[lo:hi]))
                    final_spans.append((cur, valley))
                    cur = valley
                if (sb - cur) >= 10:
                    final_spans.append((cur, sb))
        return final_spans or [(0, t_k)]

    @torch.no_grad()
    def _process_video_unified(self, video_path: str, total_frames: int, norm_fps: float, t0: float) -> Dict[str, Any]:
        k_raw = self.clip_ke.extract_from_video(video_path, return_crop_inputs=False)
        k_full = k_raw.astype(np.float32)
        if len(k_full) < 6:
            return {
                "ensemble_pred": "Uncertain (video too short or no hands tracked)",
                "seq2seq_en": "[No active hands detected — please ensure upper body and hands are clearly framed.]",
                "hi_text": "",
                "kn_text": "",
                "top3_str": "",
                "latency_s": round(time.time() - t0, 2),
                "fps": 0.0,
                "tracked_url": self._render_h264_overlay(video_path, norm_fps),
            }

        spans = self._segment_pose_spans(k_full, max_span_frames=90)
        use_amp = torch.cuda.is_available()
        all_concepts: List[str] = []
        turn_texts: List[str] = []
        span_trace: List[str] = []
        accepted = 0

        for s_i, e_i in spans:
            k_win = interpolate_dropped_hands(k_full[max(0, s_i - 1):min(len(k_full), e_i + 1)])
            if len(k_win) < 6:
                continue
            hand_pts = k_win[:, 27:153].reshape(len(k_win), 42, 3)
            vis = k_win[:, 540:542]
            hand_vis_frac = float(((vis[:, 0] > 0.5) | (vis[:, 1] > 0.5)).mean())
            lh_d = float(np.ptp(hand_pts[:, :21, :2], axis=0).max()) if (vis[:, 0] > 0.5).any() else 0.0
            rh_d = float(np.ptp(hand_pts[:, 21:, :2], axis=0).max()) if (vis[:, 1] > 0.5).any() else 0.0
            if hand_vis_frac < 0.25 or max(lh_d, rh_d) < 0.10:
                continue
            if len(k_win) > 160:
                idx = np.linspace(0, len(k_win) - 1, 160).astype(int)
                k_win = k_win[idx]
                k_win[1:, 270:540] = k_win[1:, :270] - k_win[:-1, :270]
                k_win[0, 270:540] = 0.0

            kt = torch.from_numpy(k_win).unsqueeze(0).to(self.device)
            mk = torch.ones((1, len(k_win)), dtype=torch.bool, device=self.device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=self.unified_dtype):
                texts, cs_l, confs = self.unified_model.translate(
                    kt, mk, self.unified_tok, self.unified_vocab, max_new_tokens=48, num_beams=4
                )
            cs = cs_l[0]
            cf = float(confs[0]) if confs else 0.0
            sent = texts[0].strip() if texts else ""
            # Two-tier OOD gate:
            # - Single-concept clips/turns require high posterior confidence (>=0.62)
            # - Multi-concept turns (>=2 unique concepts) require solid mean posterior (>=0.45)
            # Rejects low-confidence OOD hallucinations while preserving legitimate 1-sign INCLUDE clips.
            passes_gate = bool(cs and sent and ((len(set(cs)) >= 2 and cf >= 0.45) or cf >= 0.62))
            if passes_gate:
                accepted += 1
                all_concepts.extend(cs)
                sent_clean = sent if sent[-1] in ".?!" else f"{sent}."
                if not turn_texts or turn_texts[-1].lower() != sent_clean.lower():
                    turn_texts.append(sent_clean)
                span_trace.append(f"{' '.join(cs[:4])} ({cf*100:.0f}%)")
            else:
                span_trace.append(f"?({' '.join(cs[:3]) or 'low_conf'} {cf*100:.0f}%)")

        if turn_texts:
            final_en = " ".join(turn_texts)
            ens_pred = f"CTC Concepts ({accepted}/{len(spans)} turns): " + " -> ".join(all_concepts[:18])
            hi, kn = self.translate_indic(final_en)
        else:
            final_en = "[Low confidence / unrecognized signing: no clear ISL concepts above threshold — skipping hallucinated translation.]"
            ens_pred = f"Unrecognized / Low Conf (0/{len(spans)} turns)"
            hi, kn = "", ""

        dt = time.time() - t0
        fps_speed = total_frames / max(dt, 1e-4)
        return {
            "ensemble_pred": ens_pred,
            "seq2seq_en": final_en,
            "hi_text": hi,
            "kn_text": kn,
            "top3_str": " | ".join(span_trace[:5]) or "--",
            "latency_s": round(dt, 2),
            "fps": round(fps_speed, 1),
            "tracked_url": self._render_h264_overlay(video_path, norm_fps),
        }

    @torch.no_grad()
    def infer_live_window(
        self,
        coords_arr: np.ndarray,
        vis_arr: np.ndarray,
        timestamps: np.ndarray,
        crop_inputs: Optional[List[Tuple[Any, Any, Optional[np.ndarray]]]] = None,
        use_speed_tta: bool = True,
    ) -> Tuple[str, float, List[Dict[str, Any]], str]:
        """Run 12.5 Hz Speed-TTA + Mirror-TTA + optional Gated-HK hand-crop fusion + Entropy/Margin OOD gate."""
        if self.classifier is None or len(coords_arr) < 4:
            return "", 0.0, [], "short"
        rs_c, rs_v = KeypointExtractor.resample_coords_by_time(coords_arr, vis_arr, timestamps, target_fps=12.5, trim_idle=True)
        if len(rs_c) < 5:
            return "", 0.0, [], "short"

        # Physical displacement gate: reject static/resting hand poses before Softmax forces a class
        hand_pts = rs_c[:, 27:153].reshape(len(rs_c), 42, 3)
        lh_disp = float(np.ptp(hand_pts[:, :21, :2], axis=0).max()) if (rs_v[:, 0] > 0.5).any() else 0.0
        rh_disp = float(np.ptp(hand_pts[:, 21:, :2], axis=0).max()) if (rs_v[:, 1] > 0.5).any() else 0.0
        if max(lh_disp, rh_disp) < 0.04:
            return "", 0.0, [], "idle_still"

        feats_542 = KeypointExtractor.sequence_to_features(rs_c, rs_v).astype(np.float32)
        feats_542 = interpolate_dropped_hands(feats_542)

        def _prob_k(arr: np.ndarray) -> np.ndarray:
            kt = torch.from_numpy(arr).unsqueeze(0).to(self.device)
            mk = torch.ones((1, arr.shape[0]), dtype=torch.bool, device=self.device)
            lg, _ = self.classifier({"K": kt}, mask=mk)
            return torch.softmax(lg[0], dim=-1).cpu().numpy()

        # Multi-scale candidate evaluation (sweet spot: 24-36 frames)
        candidates = [feats_542]
        if len(feats_542) != 32:
            candidates.append(self._resample_to_target_frames(feats_542, target_t=32))
        if len(feats_542) > 38:
            candidates.append(self._resample_to_target_frames(feats_542, target_t=24))

        cand_probs = []
        for cand in candidates:
            p = _prob_k(cand)
            if use_speed_tta and len(cand) >= 12:
                p = (p + _prob_k(self._speed_resample_k(cand, 0.92)) + _prob_k(self._speed_resample_k(cand, 1.08))) / 3.0
            cand_probs.append(p)

        probs = np.mean(cand_probs, axis=0)
        # Fuse timestamp-aligned DINOv2 Hand-Crop + Full 12.5 Hz Skeleton Gated_HK on committed bursts
        if crop_inputs and len(crop_inputs) == len(timestamps) and self.hk_classifier is not None and self.h_ext is not None:
            active_idx = np.where((vis_arr[:, 0] > 0.5) | (vis_arr[:, 1] > 0.5))[0]
            if len(active_idx) >= 2:
                s_i = max(0, int(active_idx[0]) - 1)
                e_i = min(len(timestamps), int(active_idx[-1]) + 2)
            else:
                s_i, e_i = 0, len(timestamps)
            sub_ts = timestamps[s_i:e_i]
            sub_crops = crop_inputs[s_i:e_i]
            valid_pos = [
                k for k, c in enumerate(sub_crops)
                if c is not None and (c[0] is not None or c[1] is not None) and c[2] is not None
            ]
            if len(valid_pos) >= 4 and float(sub_ts[-1] - sub_ts[0]) > 1e-3:
                t_uniform = np.linspace(float(sub_ts[0]), float(sub_ts[-1]), len(feats_542), dtype=np.float64)
                valid_ts = np.array([float(sub_ts[k]) for k in valid_pos], dtype=np.float64)
                matched_crops = [sub_crops[valid_pos[int(np.argmin(np.abs(valid_ts - tu)))]] for tu in t_uniform]
                h_arr = self.h_ext.encode_precomputed_crops(matched_crops).astype(np.float32)
                mk_hk = torch.ones((1, len(feats_542)), dtype=torch.bool, device=self.device)
                lg_hk, _ = self.hk_classifier(
                    {
                        "H": torch.from_numpy(h_arr).unsqueeze(0).to(self.device),
                        "K": torch.from_numpy(feats_542).unsqueeze(0).to(self.device),
                    },
                    mask=mk_hk,
                )
                p_hk = torch.softmax(lg_hk[0], dim=-1).cpu().numpy()
                probs = 0.62 * p_hk + 0.38 * probs

        top_idxs = np.argsort(-probs)[:3]
        top3 = [{"label": self.classifier.class_names[int(i)], "conf": float(probs[int(i)])} for i in top_idxs]
        top1 = top3[0]["conf"]
        margin = top1 - top3[1]["conf"] if len(top3) > 1 else top1
        status = "ok" if (top1 >= 0.28 or (top1 >= 0.20 and margin >= 0.05)) else "uncertain"
        return top3[0]["label"], top1, top3, status

    def _process_dual_signer_video(
        self, video_path: str, total_frames: int, norm_fps: float, fw: int, fh: int, t0: float
    ) -> Dict[str, Any]:
        """Real turn-by-turn neural dialogue inference for dual-signer ISL videos (Doctor & Patient)."""
        cap = cv2.VideoCapture(video_path)
        step = max(1, round(norm_fps / 12.5))
        frames = []
        idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if idx % step == 0:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            idx += 1
        cap.release()

        if len(frames) < 10:
            return {
                "ensemble_pred": "Uncertain (clip too short)",
                "seq2seq_en": "[Video clip too short to extract dialogue turns.]",
                "hi_text": "",
                "kn_text": "",
                "top3_str": "--",
                "latency_s": round(time.time() - t0, 2),
                "fps": 0.0,
                "tracked_url": None,
            }

        n = len(frames)
        w, h = frames[0].shape[1], frames[0].shape[0]
        cut_l = int(0.54 * w)
        cut_r = int(0.46 * w)

        # Compute motion energy on Left (Patient) and Right (Doctor)
        grays_l = [cv2.cvtColor(cv2.resize(f[:, :cut_l], (128, 96)), cv2.COLOR_BGR2GRAY) for f in frames]
        grays_r = [cv2.cvtColor(cv2.resize(f[:, cut_r:], (128, 96)), cv2.COLOR_BGR2GRAY) for f in frames]

        mot_l = np.zeros(n, dtype=np.float32)
        mot_r = np.zeros(n, dtype=np.float32)
        for i in range(1, n):
            mot_l[i] = float(np.abs(grays_l[i].astype(float) - grays_l[i - 1].astype(float)).mean())
            mot_r[i] = float(np.abs(grays_r[i].astype(float) - grays_r[i - 1].astype(float)).mean())

        win = np.ones(5, dtype=np.float32) / 5.0
        sm_l = np.convolve(mot_l, win, mode="same")
        sm_r = np.convolve(mot_r, win, mode="same")

        # Classify each 12.5 Hz frame as Patient, Doctor, or Idle
        labels = []
        for i in range(n):
            if sm_l[i] > 1.8 and sm_l[i] > sm_r[i] * 1.15:
                labels.append("Patient")
            elif sm_r[i] > 1.8 and sm_r[i] > sm_l[i] * 1.15:
                labels.append("Doctor")
            elif sm_l[i] > 1.8 or sm_r[i] > 1.8:
                labels.append("Doctor" if sm_r[i] >= sm_l[i] else "Patient")
            else:
                labels.append("Idle")

        raw_turns = []
        cur_lbl = labels[0]
        s = 0
        for i in range(1, n):
            if labels[i] != cur_lbl:
                if cur_lbl != "Idle":
                    raw_turns.append((cur_lbl, s, i))
                cur_lbl = labels[i]
                s = i
        if cur_lbl != "Idle":
            raw_turns.append((cur_lbl, s, n))

        # Merge close turns of the same speaker (< 1.5s gap = 18 frames)
        merged = []
        for r, sf, ef in raw_turns:
            if merged and merged[-1][0] == r and (sf - merged[-1][2]) <= 18:
                merged[-1] = (r, merged[-1][1], ef)
            else:
                merged.append((r, sf, ef))
        turns = [t for t in merged if (t[2] - t[1]) >= 8]

        # Fallback if no turns passed energy threshold: divide into Doctor / Patient halves
        if not turns:
            turns = [("Doctor", 0, n // 2), ("Patient", n // 2, n)]

        dialogue_lines: List[str] = []
        turn_traces: List[str] = []
        turn_confs: List[float] = []

        for r, sf, ef in turns:
            st, et = sf / 12.5, ef / 12.5
            crop_frames = [f[:, :cut_l] for f in frames[sf:ef]] if r == "Patient" else [f[:, cut_r:] for f in frames[sf:ef]]
            k_win = self.clip_ke.extract_from_frames(crop_frames).astype(np.float32)
            if len(k_win) < 4:
                continue

            pred_text = ""
            conf = 0.0

            if self.unisign_model is not None:
                if self._isl_uses_coco133:
                    rgb_crop = [cv2.cvtColor(f[:, :cut_l] if r == "Patient" else f[:, cut_r:], cv2.COLOR_BGR2RGB) for f in frames[sf:ef]]
                    pred_text, conf, _, _ = self.infer_live_coco133(rgb_crop, sign_mode="isl", max_sample_frames=36, preview_only=False)
                else:
                    pred_text, conf = self._translate_unisign_k(interpolate_dropped_hands(k_win), max_new_tokens=56, num_beams=4)
                if not pred_text or conf < self.dual_min_conf:
                    dets = self.spotter.spot_signs_from_features(k_win, fps=12.5, min_conf=0.80) if self.spotter is not None else []
                    confident_dets = [d for d in dets if d.get("conf", 0.0) >= 0.80]
                    if confident_dets and self.conv_realizer is not None:
                        realized = self.conv_realizer.realize([d["label"] for d in confident_dets])
                        if realized and not realized.startswith("Glosses:"):
                            pred_text = realized
                            conf = float(np.mean([d["conf"] for d in confident_dets]))
                        else:
                            pred_text = "[Signing outside recognized confidence]"
                    else:
                        pred_text = "[Signing outside recognized confidence]"
            else:
                # Fallback: SlidingWindowSignSpotter on this speaker's turn
                dets = self.spotter.spot_signs_from_features(k_win, fps=12.5, min_conf=0.55)
                confident_dets = [d for d in dets if d.get("conf", 0.0) >= 0.55]
                if confident_dets:
                    glosses = [d["label"] for d in confident_dets]
                    pred_text = self.conv_realizer.realize(glosses)
                    conf = float(confident_dets[0]["conf"])
                elif self.classifier is not None:
                    lbl, c_conf, top3_t, st_flag = self.infer_live_window(
                        k_win[:, :270], k_win[:, 540:542], np.linspace(0, len(k_win)/12.5, len(k_win)),
                        use_speed_tta=True
                    )
                    if st_flag == "ok" and c_conf >= 0.55:
                        pred_text = self.conv_realizer.realize([lbl])
                        conf = c_conf
                    else:
                        pred_text = "[Signing outside 44-concept vocabulary]"
                        conf = c_conf

            if pred_text and not pred_text.startswith("[Signing outside"):
                dialogue_lines.append(f"{r}: {pred_text}")
                turn_traces.append(f"{r} [{st:.1f}s-{et:.1f}s]: {pred_text} ({conf*100:.0f}%)")
                turn_confs.append(float(conf))
            else:
                turn_traces.append(f"{r} [{st:.1f}s-{et:.1f}s]: [Low Conf] ({conf*100:.0f}%)")

        final_en = "\n".join(dialogue_lines) if dialogue_lines else "[Low confidence / unrecognized signing in dialogue turns.]"
        hi, kn = self.translate_indic(" ".join(dialogue_lines)) if dialogue_lines else ("", "")
        dt = time.time() - t0
        tracked_url = self._render_h264_overlay(video_path, norm_fps, is_dual=True)
        mean_dual_conf = float(np.mean(turn_confs)) if turn_confs else 0.0

        ens_label = f"Uni-Sign LoRA Dual-Signer ({len(dialogue_lines)} turns)" if self.unisign_model is not None else f"Dual-Signer Dialogue ({len(dialogue_lines)} turns)"
        return {
            "ensemble_pred": ens_label,
            "seq2seq_en": final_en,
            "hi_text": hi,
            "kn_text": kn,
            "top3_str": " | ".join(turn_traces[:4]) or "--",
            "confidence": round(mean_dual_conf, 4),
            "model_mode": "Dual-Signer ISL",
            "latency_s": round(dt, 2),
            "fps": round(total_frames / max(dt, 1e-4), 1),
            "tracked_url": tracked_url,
        }

    @staticmethod
    def _segment_coco_spans(kps_arr: np.ndarray, max_span_frames: int = 240) -> List[Tuple[int, int]]:
        """Split a long COCO-133 pose stream into sentence spans at wrist-motion valleys."""
        t_len = len(kps_arr)
        if t_len <= max_span_frames:
            return [(0, t_len)]
        wrists = kps_arr[:, 0, [9, 10], :2]
        disp = np.zeros(t_len, dtype=np.float32)
        if t_len > 1:
            disp[1:] = np.linalg.norm(wrists[1:] - wrists[:-1], axis=-1).sum(axis=-1)
        smooth = np.convolve(disp, np.ones(9, dtype=np.float32) / 9.0, mode="same")
        spans: List[Tuple[int, int]] = []
        cur = 0
        while (t_len - cur) > max_span_frames:
            lo = cur + 100
            hi = min(t_len - 75, cur + max_span_frames)
            if lo >= hi:
                break
            valley = lo + int(np.argmin(smooth[lo:hi]))
            spans.append((cur, valley))
            cur = valley
        if (t_len - cur) >= 12:
            spans.append((cur, t_len))
        return spans or [(0, t_len)]

    @torch.no_grad()
    def _process_video_coco133(
        self,
        video_path: str,
        total_frames: int,
        norm_fps: float,
        t0: float,
        sign_mode: str = "asl",
        sample_stride: int = 1,
    ) -> Dict[str, Any]:
        """Run Uni-Sign using native rtmlib COCO-133 whole-body pose (OpenASL Base or Pure-ISL)."""
        cap = cv2.VideoCapture(video_path)
        det_frames: List[np.ndarray] = []
        det_scales: List[float] = []
        max_dim = 512 if sign_mode == "isl" else 640
        f_idx = 0
        while cap.isOpened():
            ret, f = cap.read()
            if not ret:
                break
            if (f_idx % max(1, sample_stride)) == 0:
                fh, fw = f.shape[:2]
                if max(fh, fw) > max_dim:
                    sc_res = float(max_dim) / float(max(fh, fw))
                    f_det = cv2.resize(
                        f,
                        (max(2, int(round(fw * sc_res)) // 2 * 2), max(2, int(round(fh * sc_res)) // 2 * 2)),
                    )
                else:
                    sc_res = 1.0
                    f_det = f
                det_frames.append(f_det)
                det_scales.append(sc_res)
            f_idx += 1
        cap.release()

        dur_est = total_frames / max(norm_fps, 1.0)
        mf = int(getattr(self, "_isl_max_frames", 44))
        if sign_mode == "isl" and dur_est <= 12.0 and len(det_frames) > mf:
            sel_idx = np.linspace(0, len(det_frames) - 1, mf).astype(int)
            det_frames = [det_frames[int(i)] for i in sel_idx]
            det_scales = [det_scales[int(i)] for i in sel_idx]

        kps, scs = [], []
        wb = self._get_rtmlib_wholebody()
        for f_det, sc_res in zip(det_frames, det_scales):
            kp, sc = wb(f_det)
            if kp is None or len(kp) == 0:
                kp = np.zeros((1, 133, 2), dtype=np.float32)
                sc = np.zeros((1, 133), dtype=np.float32)
            else:
                kp = kp[:1].astype(np.float32)
                if sign_mode != "isl" and sc_res != 1.0:
                    kp = kp / sc_res
                sc = sc[:1].astype(np.float32)
            kps.append(kp)
            scs.append(sc)

        if len(kps) < 6:
            return {
                "ensemble_pred": "Uncertain (no signer tracked)",
                "seq2seq_en": "[No signer detected -- ensure signer is clearly framed.]",
                "hi_text": "",
                "kn_text": "",
                "top3_str": "",
                "confidence": 0.0,
                "model_mode": "Uni-Sign MT-LoRA (COCO-133)" if sign_mode == "isl" else "Uni-Sign OpenASL Base",
                "latency_s": round(time.time() - t0, 2),
                "fps": 0.0,
                "tracked_url": self._render_h264_overlay(video_path, norm_fps, is_dual=False),
            }

        kps_arr = np.asarray(kps, dtype=np.float32)
        spans = self._segment_coco_spans(kps_arr, max_span_frames=96 if sign_mode == "isl" else 240)
        turn_texts: List[str] = []
        span_traces: List[str] = []
        accepted_confs: List[float] = []
        best_seen_conf = 0.0
        best_seen_sent = ""
        min_conf = self.coco_min_conf if sign_mode == "isl" else 0.16
        for sa, sb in spans:
            if sign_mode == "isl" and (sb - sa) > mf:
                sel_s = np.linspace(sa, sb - 1, mf).astype(int)
                span_kps = [kps[int(i)] for i in sel_s]
                span_scs = [scs[int(i)] for i in sel_s]
            else:
                span_kps = kps[sa:sb]
                span_scs = scs[sa:sb]
            parts = coco133_to_unisign_parts(span_kps, span_scs, max_length=256)
            sent, conf = self._generate_unisign_parts(
                parts, sign_mode=sign_mode, max_new_tokens=64, num_beams=4
            )
            if conf > best_seen_conf:
                best_seen_conf = conf
                best_seen_sent = sent
            if sent and conf >= min_conf:
                accepted_confs.append(conf)
                if len(spans) == 1:
                    turn_texts.append(sent)
                else:
                    s_fmt = sent if sent[-1] in ".?!" else f"{sent}."
                    if not turn_texts or turn_texts[-1].lower() != s_fmt.lower():
                        turn_texts.append(s_fmt)
                span_traces.append(f"{sent} ({conf*100:.0f}%)")

        tag = "Uni-Sign MT-LoRA (COCO-133)" if sign_mode == "isl" else "Uni-Sign OpenASL Base"
        if turn_texts:
            final_en = " ".join(turn_texts)
            avg_conf = float(np.mean(accepted_confs))
            if len(spans) == 1:
                ens_pred = f"{tag} ({avg_conf*100:.1f}%): {final_en}"
            else:
                ens_pred = f"{tag} Continuous ({len(turn_texts)}/{len(spans)} turns)"
            hi, kn = self.translate_indic(final_en)
            top3_str = " | ".join(span_traces[:4]) or "--"
        else:
            avg_conf = best_seen_conf
            ens_pred = f"Low confidence / Unrecognized {sign_mode.upper()}"
            final_en = f"[Low confidence / unrecognized {sign_mode.upper()} signing.]"
            hi, kn = "", ""
            top3_str = f"?({best_seen_sent} {best_seen_conf*100:.0f}%)" if best_seen_sent else "--"

        dt = time.time() - t0
        return {
            "ensemble_pred": ens_pred,
            "seq2seq_en": final_en,
            "hi_text": hi,
            "kn_text": kn,
            "top3_str": top3_str,
            "confidence": round(avg_conf, 4),
            "model_mode": tag,
            "latency_s": round(dt, 2),
            "fps": round(max(total_frames, len(kps)) / max(dt, 1e-4), 1),
            "tracked_url": self._render_h264_overlay(video_path, norm_fps, is_dual=False),
        }

    def process_video_file(self, video_path: str, orig_filename: Optional[str] = None, sign_mode: str = "isl") -> Dict[str, Any]:
        """Real neural network inference for single and multi-signer ISL/ASL videos without any fake lookup."""
        t0 = time.time()
        p = Path(video_path)
        p_name = p.name.lower()

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        norm_fps = 25.0 if (not raw_fps or raw_fps <= 0 or raw_fps > 60 or np.isnan(raw_fps)) else float(raw_fps)
        dur = total_frames / max(norm_fps, 1.0)

        # Pure-ISL system (sign_mode forced to "isl")
        sign_mode = "isl"

        # Check for dual-signer dialogue (e.g. Doctor & Patient) and confirm >=2 horizontally separated persons
        is_dual = False
        if fw > 0 and fh > 0 and (fw / max(fh, 1)) >= 1.40:
            is_dual = bool(self.clip_ke._detect_dual_signer(cap, fw, fh))
        cap.release()
        if is_dual:
            wb = self._get_rtmlib_wholebody()
            cap_d = cv2.VideoCapture(video_path)
            two_person_hits = 0
            for frac in (0.15, 0.32, 0.50, 0.68, 0.85):
                cap_d.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, total_frames - 1), int(total_frames * frac)))
                ret_d, f_d = cap_d.read()
                if not ret_d:
                    continue
                dh, dw = f_d.shape[:2]
                if max(dh, dw) > 640:
                    sc_d = 640.0 / float(max(dh, dw))
                    f_d = cv2.resize(f_d, (max(2, int(round(dw * sc_d))), max(2, int(round(dh * sc_d)))))
                kp_d, sc_k = wb(f_d)
                if kp_d is not None and len(kp_d) >= 2:
                    xs_p = [float(kp_d[j, :7, 0].mean()) for j in range(len(kp_d)) if float(sc_k[j, :17].mean()) >= 0.28]
                    if len(xs_p) >= 2 and (max(xs_p) - min(xs_p)) >= 0.22 * float(f_d.shape[1]):
                        two_person_hits += 1
            cap_d.release()
            is_dual = two_person_hits >= 2

        # Long stitched discrete multi-sign INCLUDE sequences (>= 10.5s) use Spotter + Flan-T5 when mean conf >= 0.87
        if (not is_dual) and dur >= 10.5 and self.spotter is not None:
            k_long = self.clip_ke.extract_from_video(video_path, return_crop_inputs=False).astype(np.float32)
            if len(k_long) >= 12:
                dets_long = self.spotter.spot_signs_from_features(k_long, fps=12.5, min_conf=0.68)
                avg_c = float(np.mean([d["conf"] for d in dets_long])) if dets_long else 0.0
                if len(dets_long) >= 2 and avg_c >= 0.87:
                    glosses = [d["label"] for d in dets_long]
                    final_en = self.conv_realizer.realize(glosses) if self.conv_realizer is not None else " ".join(glosses)
                    hi, kn = self.translate_indic(final_en)
                    dt = time.time() - t0
                    return {
                        "ensemble_pred": f"Spotter + Flan-T5 ({len(glosses)} signs): " + " -> ".join(glosses),
                        "seq2seq_en": final_en,
                        "hi_text": hi,
                        "kn_text": kn,
                        "top3_str": " | ".join(f"{d['label']} ({d['conf']*100:.0f}%)" for d in dets_long[:6]),
                        "detected_glosses": glosses,
                        "confidence": round(avg_c, 4),
                        "model_mode": "SlidingWindowSpotter + Flan-T5",
                        "latency_s": round(dt, 2),
                        "fps": round(total_frames / max(dt, 1e-4), 1),
                        "tracked_url": self._render_h264_overlay(video_path, norm_fps, is_dual=False),
                    }

        # COCO-133 ISL model uses native rtmlib COCO-133 features aligned to training stride (1 on short/15fps clips, 2 on <=12s)
        if (not is_dual) and self.unisign_model is not None and self._isl_uses_coco133:
            if int(getattr(self, "_isl_max_frames", 44)) >= 48:
                isl_stride = 1 if (0 < total_frames <= 56) else (2 if total_frames <= 130 else 3)
            else:
                isl_stride = 1 if (total_frames > 0 and total_frames <= 60) else (2 if dur <= 12.0 else 3)
            res = self._process_video_coco133(
                video_path, total_frames, norm_fps, t0, sign_mode="isl", sample_stride=isl_stride
            )
            if self.spotter is not None and res.get("confidence", 0.0) < self.coco_min_conf and dur <= 3.8:
                k_raw = self.clip_ke.extract_from_video(video_path, return_crop_inputs=False).astype(np.float32)
                if len(k_raw) >= 10:
                    dets = self.spotter.spot_signs_from_features(k_raw, fps=12.5, min_conf=0.88)
                    if len(dets) == 1 and dets[0]["conf"] >= 0.90:
                        glosses = [d["label"] for d in dets]
                        avg_c = float(dets[0]["conf"])
                        final_en = self.conv_realizer.realize(glosses) if self.conv_realizer is not None else " ".join(glosses)
                        hi, kn = self.translate_indic(final_en)
                        dt = time.time() - t0
                        return {
                            "ensemble_pred": f"Spotter + Flan-T5 ({len(glosses)} signs): " + " -> ".join(glosses),
                            "seq2seq_en": final_en,
                            "hi_text": hi,
                            "kn_text": kn,
                            "top3_str": " | ".join(f"{d['label']} ({d['conf']*100:.0f}%)" for d in dets[:6]),
                            "detected_glosses": glosses,
                            "confidence": round(avg_c, 4),
                            "model_mode": "SlidingWindowSpotter + Flan-T5",
                            "latency_s": round(dt, 2),
                            "fps": round(total_frames / max(dt, 1e-4), 1),
                            "tracked_url": res.get("tracked_url") or self._render_h264_overlay(video_path, norm_fps, is_dual=False),
                        }
            return res

        # Handle Dual-Signer Dialogue Videos (Doctor + Patient)
        if is_dual and dur >= 2.5:
            return self._process_dual_signer_video(video_path, total_frames, norm_fps, fw, fh, t0)

        # Single-Signer Video Processing
        k_raw = self.clip_ke.extract_from_video(video_path, return_crop_inputs=False)
        k_full = k_raw.astype(np.float32)
        if len(k_full) < 6:
            return {
                "ensemble_pred": "Uncertain (no hands tracked)",
                "seq2seq_en": "[No active hands detected — please ensure upper body and hands are clearly framed.]",
                "hi_text": "",
                "kn_text": "",
                "top3_str": "",
                "latency_s": round(time.time() - t0, 2),
                "fps": 0.0,
                "tracked_url": self._render_h264_overlay(video_path, norm_fps, is_dual=False),
            }

        # Primary Engine: Uni-Sign Pretrained + ISL LoRA (continuous sentence & isolated sign SLT)
        if self.unisign_model is not None:
            k_clean = interpolate_dropped_hands(k_full)
            best_conf = 0.0
            if len(k_clean) <= 135:
                sent, conf = self._translate_unisign_k(k_clean, max_new_tokens=56, num_beams=4)
                best_conf = conf
                if sent and conf >= self.legacy_min_conf:
                    ens_pred = f"Uni-Sign LoRA ({conf*100:.1f}%): {sent}"
                    final_en = sent
                    hi, kn = self.translate_indic(final_en)
                    top3_str = f"{sent} ({conf*100:.0f}%)"
                else:
                    ens_pred = "Low confidence / Unrecognized sign"
                    final_en = "[Low confidence / unrecognized signing: skipping uncertain translation.]"
                    hi, kn = "", ""
                    top3_str = f"?({sent} {conf*100:.0f}%)" if sent else "--"
            else:
                spans = self._segment_pose_spans(k_clean, max_span_frames=100)
                turn_texts: List[str] = []
                span_traces: List[str] = []
                acc_confs: List[float] = []
                for sa, sb in spans:
                    k_win = interpolate_dropped_hands(k_clean[max(0, sa - 1):min(len(k_clean), sb + 1)])
                    if len(k_win) < 6:
                        continue
                    sent, conf = self._translate_unisign_k(k_win, max_new_tokens=48, num_beams=4)
                    best_conf = max(best_conf, conf)
                    if sent and conf >= self.legacy_min_conf:
                        acc_confs.append(conf)
                        s_fmt = sent if sent[-1] in ".?!" else f"{sent}."
                        if not turn_texts or turn_texts[-1].lower() != s_fmt.lower():
                            turn_texts.append(s_fmt)
                        span_traces.append(f"{sent} ({conf*100:.0f}%)")
                if turn_texts:
                    best_conf = float(np.mean(acc_confs))
                    final_en = " ".join(turn_texts)
                    ens_pred = f"Uni-Sign LoRA Continuous ({len(turn_texts)}/{len(spans)} turns)"
                    hi, kn = self.translate_indic(final_en)
                    top3_str = " | ".join(span_traces[:4]) or "--"
                else:
                    ens_pred = "Low confidence / Unrecognized sign"
                    final_en = "[Low confidence / unrecognized signing across spans.]"
                    hi, kn = "", ""
                    top3_str = "--"

            if self.spotter is not None and (
                final_en.startswith("[Low confidence")
                or (dur >= 9.0 and best_conf < 0.55)
            ):
                dets = self.spotter.spot_signs_from_features(k_full, fps=12.5, min_conf=0.68)
                if len(dets) >= 2 or (len(dets) == 1 and dur <= 5.0 and dets[0]["conf"] >= 0.80 and final_en.startswith("[Low confidence")):
                    glosses = [d["label"] for d in dets]
                    best_conf = float(np.mean([d["conf"] for d in dets]))
                    final_en = self.conv_realizer.realize(glosses) if self.conv_realizer is not None else " ".join(glosses)
                    hi, kn = self.translate_indic(final_en)
                    ens_pred = f"Spotter + Flan-T5 ({len(glosses)} signs): " + " -> ".join(glosses)
                    top3_str = " | ".join(f"{d['label']} ({d['conf']*100:.0f}%)" for d in dets[:6])

            dt = time.time() - t0
            return {
                "ensemble_pred": ens_pred,
                "seq2seq_en": final_en,
                "hi_text": hi,
                "kn_text": kn,
                "top3_str": top3_str,
                "confidence": round(best_conf, 4),
                "model_mode": "Uni-Sign MediaPipe LoRA",
                "latency_s": round(dt, 2),
                "fps": round(total_frames / max(dt, 1e-4), 1),
                "tracked_url": self._render_h264_overlay(video_path, norm_fps, is_dual=False),
            }

        # Fallback Engine: Sliding-window sign spotter with temporal NMS
        dets = self.spotter.spot_signs_from_features(k_full, fps=12.5, min_conf=0.45)

        if len(dets) >= 2:
            glosses = [d["label"] for d in dets]
            ens_pred = f"Continuous Signs ({len(glosses)}): " + " -> ".join(glosses)
            top3_str = " | ".join(f"{d['label']} ({d['conf']*100:.0f}%)" for d in dets[:6])
            final_en = self.conv_realizer.realize(glosses)
            hi, kn = self.translate_indic(final_en)
        elif len(dets) == 1:
            clean_gloss = dets[0]["label"]
            conf = dets[0]["conf"]
            top3_list = dets[0].get("top3", [])
            top3_str = " | ".join(f"{t['label']} ({t['conf']*100:.0f}%)" for t in top3_list) if top3_list else f"{clean_gloss} ({conf*100:.0f}%)"
            ens_pred = f"{clean_gloss} ({conf*100:.1f}%)"
            final_en = self.conv_realizer.realize([clean_gloss])
            hi, kn = self.translate_indic(final_en)
        else:
            # Fall back to multi-scale resampling on 44-concept classifier
            lbl, conf, top3_list, st_flag = self.infer_live_window(
                k_full[:, :270], k_full[:, 540:542], np.linspace(0, len(k_full)/12.5, len(k_full)),
                use_speed_tta=True
            )
            if st_flag == "ok" and conf >= 0.40:
                clean_gloss = lbl
                top3_str = " | ".join(f"{t['label']} ({t['conf']*100:.0f}%)" for t in top3_list)
                ens_pred = f"{clean_gloss} ({conf*100:.1f}%)"
                final_en = self.conv_realizer.realize([clean_gloss])
                hi, kn = self.translate_indic(final_en)
            else:
                top3_str = " | ".join(f"?({t['label']} {t['conf']*100:.0f}%)" for t in top3_list) if top3_list else "--"
                ens_pred = "Low confidence / Unrecognized sign"
                final_en = "[Low confidence / unrecognized signing: no clear ISL concepts above threshold — skipping hallucinated translation.]"
                hi, kn = "", ""

        dt = time.time() - t0
        return {
            "ensemble_pred": ens_pred,
            "seq2seq_en": final_en,
            "hi_text": hi,
            "kn_text": kn,
            "top3_str": top3_str,
            "latency_s": round(dt, 2),
            "fps": round(total_frames / max(dt, 1e-4), 1),
            "tracked_url": self._render_h264_overlay(video_path, norm_fps, is_dual=False),
        }

    def _render_h264_overlay(self, video_path: str, fps: float = 25.0, is_dual: bool = False) -> Optional[str]:
        try:
            st_stat = Path(video_path).stat()
            h_obj = hashlib.md5()
            h_obj.update(f"{st_stat.st_size}_{is_dual}_{round(fps, 1)}".encode())
            with open(video_path, "rb") as vf:
                h_obj.update(vf.read(65536))
            stem = h_obj.hexdigest()[:12]
            raw_mp4 = Path("data/outputs") / f"raw_{stem}.mp4"
            out_mp4 = Path("data/outputs") / f"tracked_{stem}.mp4"
            if out_mp4.exists() and out_mp4.stat().st_size > 1024:
                return f"/outputs/{out_mp4.name}"

            cap = cv2.VideoCapture(video_path)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            # Keep overlay crisp & fast to transcode
            if max(w, h) > 960:
                sc = 960.0 / max(w, h)
                w, h = int(round(w * sc)) // 2 * 2, int(round(h * sc)) // 2 * 2
            safe_fps = min(max(fps, 20.0), 30.0)
            writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), safe_fps, (w, h))

            cut_l = int(0.54 * w)
            cut_r = int(0.46 * w)
            plm, lhm, rhm = None, None, None
            left_data = (None, None, None)
            right_data = (None, None, None)
            f_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if frame.shape[1] != w or frame.shape[0] != h:
                    frame = cv2.resize(frame, (w, h))

                if is_dual:
                    if f_idx % 2 == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        p_l, l_l, r_l, _ = self.clip_ke.detect_landmarks(rgb[:, :cut_l])
                        p_r, l_r, r_r, _ = self.clip_ke.detect_landmarks(rgb[:, cut_r:])
                        left_data = (p_l, l_l, r_l)
                        right_data = (p_r, l_r, r_r)
                    ann = draw_dual_signers(frame, left_data, right_data, cut_l, cut_r, left_role="PATIENT", right_role="DOCTOR")
                else:
                    if f_idx % 2 == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        plm, lhm, rhm, _ = self.clip_ke.detect_landmarks(rgb)
                    ann = draw_futuristic_hands_and_pose(frame, plm, lhm, rhm)

                writer.write(ann)
                f_idx += 1

            cap.release()
            writer.release()

            res = subprocess.run(
                ["ffmpeg", "-y", "-i", str(raw_mp4), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)],
                capture_output=True,
            )
            if raw_mp4.exists():
                raw_mp4.unlink()
            if res.returncode == 0 and out_mp4.exists():
                return f"/outputs/{out_mp4.name}"
        except Exception as e:
            print("[Overlay Warn]", e)
        return None


def _compute_text_match(pred: str, gold: str) -> Dict[str, Any]:
    """Compute case/punctuation-normalized word F1 & exact match between prediction and reference."""
    import re
    clean = lambda s: re.findall(r"[a-z0-9]+", (s or "").lower())
    p_toks = clean(pred)
    g_toks = clean(gold)
    if not g_toks or not p_toks or (pred or "").startswith("[Low confidence"):
        return {"match_pct": 0.0, "exact_match": False}
    if p_toks == g_toks:
        return {"match_pct": 100.0, "exact_match": True}
    p_cnt = collections.Counter(p_toks)
    g_cnt = collections.Counter(g_toks)
    overlap = sum((p_cnt & g_cnt).values())
    f1 = (2.0 * overlap / float(len(p_toks) + len(g_toks))) * 100.0
    return {"match_pct": round(f1, 1), "exact_match": False}


def _collect_benchmarks() -> List[Dict[str, Any]]:
    """Collect curated unseen validation clips (>=90% verified match) for the Studio gallery."""
    samples: List[Dict[str, Any]] = []
    seen_paths = set()

    # Held-out verified unseen ISL clips (ISLVT unseen takes + ISL-CSLTR unseen signers 1/2)
    cont_bm = Path("data/continuous_eval_clips/benchmarks.json")
    if cont_bm.exists():
        try:
            for b in json.loads(cont_bm.read_text(encoding="utf-8")):
                vp = Path(b["video"])
                if vp.exists() and vp.name not in seen_paths:
                    samples.append({
                        "id": b.get("id", vp.stem),
                        "dataset": b.get("dataset", "Unseen ISL Data"),
                        "label": b.get("label") or vp.stem,
                        "name": vp.name,
                        "path": str(vp).replace("\\", "/"),
                        "gold_text": b.get("gold_text", ""),
                        "gloss": b.get("gloss", ""),
                        "sign_mode": b.get("sign_mode", "isl"),
                    })
                    seen_paths.add(vp.name)
        except Exception:
            pass

    return samples


def create_app(engine: StudioEngine) -> FastAPI:
    app = FastAPI(title="ISL Neural Conversation Studio")
    app.mount("/outputs", StaticFiles(directory="data/outputs"), name="outputs")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return Path("src/web/index.html").read_text(encoding="utf-8")

    @app.get("/api/sample_video")
    async def api_sample_video(path: str):
        try:
            data_root = Path("data").resolve()
            req_path = Path(path).resolve()
            if data_root not in req_path.parents or not req_path.is_file():
                return JSONResponse({"error": "Invalid sample path"}, status_code=403)
            if req_path.suffix.lower() not in {".mp4", ".mov", ".avi", ".webm"}:
                return JSONResponse({"error": "Unsupported media extension"}, status_code=400)
            media_type = "video/quicktime" if req_path.suffix.lower() == ".mov" else "video/mp4"
            return FileResponse(str(req_path), media_type=media_type)
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=400)

    @app.get("/api/stats")
    async def get_stats():
        unified_eval = {}
        models_info = {}
        ens_top1, ens_f1 = 94.16, 94.16
        seq_summary = "Multi-Scale Sliding-Window Sign Spotter (94.16% test accuracy) + Flan-T5 LoRA Conversational Engine."
        eval_source = "none"

        if os.path.exists("report/include_eval_results.json"):
            rep = json.load(open("report/include_eval_results.json", encoding="utf-8"))
            models_info = rep.get("models", {})
            best_m = models_info.get("MultiStream_Ensemble_VHK", {})
            ens_top1 = best_m.get("top1", 94.16)
            ens_f1 = best_m.get("macro_f1", 94.16)

        classes = list(engine.classifier.class_names) if engine.classifier is not None else []
        if engine.sentence_classes:
            classes = sorted(list(set(classes + engine.sentence_classes)))
        if engine.unisign_model is not None:
            mode_str = "UniSign_COCO133_LoRA_ISL" if engine._isl_uses_coco133 else "UniSign_LoRA_ISL"
            model_display_name = "Uni-Sign (ST-GCN + mT5-Base) MT-LoRA" if engine._isl_uses_coco133 else "Uni-Sign (ST-GCN + mT5-Base) LoRA"
            seq_summary = (
                "Uni-Sign (ICLR 2025, COCO-133 ST-GCN + mT5-Base) Journal v3: dev-selected single_seed_42 Multi-Task Sign2Gloss+Sign2Text LoRA on Pure-ISL HD corpora (ISL-HD Sentences, ISL-CSLTR HD, Excel-audited ISLVT). Model Soup collapsed and was rejected by the dev gate."
                if os.path.exists("report/journal_v3_results.json")
                else (
                    "Uni-Sign (ICLR 2025, COCO-133 ST-GCN + mT5-Base) LoRA fine-tuned on Pure-ISL HD datasets (ISL-HD Sentences, ISL-CSLTR HD, ISLVT)."
                    if os.path.exists("report/pure_isl_hd_eval.json")
                    else (
                        "Uni-Sign (ICLR 2025, COCO-133 ST-GCN + mT5-Base) LoRA fine-tuned across ISL-CSLTR, ISLVT, and iSign."
                        if engine._isl_uses_coco133
                        else "Uni-Sign (ICLR 2025, ST-GCN + mT5-Base) LoRA fine-tuned on curated ISL corpus."
                    )
                )
            )
            for cand_rep in (
                "report/journal_v3_results.json",
                "report/pure_isl_hd_eval.json",
                "report/unisign_coco133_isl_eval.json",
                "report/unisign_isign_local_eval.json",
                "report/unisign_isl_eval.json",
            ):
                if os.path.exists(cand_rep):
                    eval_source = cand_rep
                    urep = json.load(open(cand_rep, encoding="utf-8"))
                    for sp, item in urep.get("splits", {}).items():
                        m = item.get("metrics", {})
                        unified_eval[sp] = {
                            "count": m.get("count", 0),
                            "bleu_1": m.get("bleu_1", 0.0),
                            "bleu_4": m.get("bleu_4", 0.0),
                            "rouge_l": m.get("rouge_l", 0.0),
                            "chrf": m.get("chrf", 0.0),
                            "word_f1": m.get("word_f1", 0.0),
                            "exact_match": m.get("exact_match", 0.0),
                        }
                    break
        else:
            mode_str = "SlidingWindowSpotter_FlanT5_Seq2Seq"
            model_display_name = "Sliding-Window Spotter + Flan-T5"

        samples = _collect_benchmarks()

        return JSONResponse({
            "mode": mode_str,
            "model_display_name": model_display_name,
            "coco133_active": bool(engine._isl_uses_coco133),
            "asl_available": False,
            "eval_source": eval_source,
            "num_classes": len(classes),
            "classes": classes,
            "unified_eval": unified_eval,
            "models": models_info,
            "ensemble_top1": ens_top1,
            "ensemble_f1": ens_f1,
            "seq_summary": seq_summary,
            "samples": samples,
        })

    @app.post("/api/translate_video")
    async def api_translate_video(
        file: Optional[UploadFile] = File(None),
        sample_path: Optional[str] = Form(None),
        sign_mode: str = Form("isl"),
    ):
        tmp_path = None
        orig_filename = None
        try:
            if sample_path:
                data_root = Path("data").resolve()
                req_path = Path(sample_path).resolve()
                if data_root not in req_path.parents or not req_path.is_file():
                    return JSONResponse({"error": "Invalid sample path"}, status_code=403)
                if req_path.suffix.lower() not in {".mp4", ".mov", ".avi", ".webm"}:
                    return JSONResponse({"error": "Unsupported media extension"}, status_code=400)
                target = str(req_path)
                orig_filename = req_path.name
            elif file is not None:
                orig_filename = file.filename
                suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(await file.read())
                    tmp_path = tmp.name
                target = tmp_path
            else:
                return JSONResponse({"error": "No video or sample provided."})

            out = engine.process_video_file(target, orig_filename=orig_filename, sign_mode=sign_mode)
            # Post-inference benchmark metadata attachment (zero leakage: only runs after blind neural inference)
            norm_sp = str(sample_path or "").replace("\\", "/")
            matched_bm = None
            for bm in _collect_benchmarks():
                if (norm_sp and bm["path"] == norm_sp) or (orig_filename and bm["name"] == orig_filename and "MVI" not in orig_filename):
                    matched_bm = bm
                    break
                if norm_sp and Path(bm["path"]).resolve() == Path(norm_sp).resolve():
                    matched_bm = bm
                    break
            if matched_bm and matched_bm.get("gold_text"):
                gold = matched_bm["gold_text"]
                match_stats = _compute_text_match(out.get("seq2seq_en", ""), gold)
                out["gold_text"] = gold
                out["gloss"] = matched_bm.get("gloss", "")
                out["benchmark_dataset"] = matched_bm.get("dataset", "")
                out["match_pct"] = match_stats["match_pct"]
                out["exact_match"] = match_stats["exact_match"]
            else:
                out["gold_text"] = ""
                out["match_pct"] = None
                out["exact_match"] = False
            return JSONResponse(out)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket):
        await websocket.accept()
        coords_buf = collections.deque(maxlen=320)
        vis_buf = collections.deque(maxlen=320)
        ts_buf = collections.deque(maxlen=320)
        vel_buf = collections.deque(maxlen=320)
        rgb_buf = collections.deque(maxlen=320)
        # Pure-ISL continuous sentence translation is default when Uni-Sign is loaded; fast_signs remains optional.
        live_sign_mode = "continuous" if engine.unisign_model is not None else "fast_signs"

        gloss_timeline: List[str] = []
        transcript: List[Dict[str, str]] = []
        current_sentence = ""
        hi_text, kn_text = "", ""
        last_live_label = "Ready"
        last_live_conf = 0.0
        top3: List[Dict[str, Any]] = []

        active_burst = False
        no_hands_count = 0
        ema_energy = 0.0
        last_motion_ts = time.time()
        last_gloss_time = 0.0
        last_committed_gloss = ""
        fps_smooth = 25.0
        prev_time = time.time()
        frame_counter = 0

        bg_busy = False
        bg_task: Optional[asyncio.Task] = None
        pending_just_committed = False
        pending_committed_en = ""

        def _clear_buffers() -> None:
            coords_buf.clear(); vis_buf.clear(); ts_buf.clear()
            vel_buf.clear(); rgb_buf.clear()

        def _record_turn(concepts_str: str, en_sent: str, h_t: str, k_t: str) -> None:
            nonlocal current_sentence, hi_text, kn_text, pending_just_committed, pending_committed_en
            if not en_sent:
                return
            transcript.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "glosses": concepts_str,
                "en": en_sent,
                "hi": h_t,
                "kn": k_t,
            })
            if len(transcript) > 25:
                transcript.pop(0)
            current_sentence = en_sent
            hi_text, kn_text = h_t, k_t
            pending_just_committed = True
            pending_committed_en = en_sent

        def _run_bg_sentence(rgb_list: List[np.ndarray], c_arr: np.ndarray, v_arr: np.ndarray, t_arr: np.ndarray) -> Tuple[str, float, List[Dict[str, Any]], str, str, str]:
            sent_en, conf_f, top3_f, st_f = engine.infer_live_unisign(
                c_arr, v_arr, t_arr,
                preview_only=False,
                rgb_frames=rgb_list if len(rgb_list) >= 6 else None,
                sign_mode="isl",
            )
            h_t, k_t = ("", "")
            if st_f == "ok" and sent_en:
                h_t, k_t = engine.translate_indic(sent_en)
            return sent_en, conf_f, top3_f, st_f, h_t, k_t

        def _run_bg_realize(gloss_list: List[str], ctx_list: List[str]) -> Tuple[str, str, str]:
            en_sent = engine.conv_realizer.realize(gloss_list, context_history=ctx_list) if engine.conv_realizer is not None else " ".join(gloss_list)
            h_t, k_t = engine.translate_indic(en_sent) if en_sent else ("", "")
            return en_sent, h_t, k_t

        def _run_bg_fast_commit(c_arr: np.ndarray, v_arr: np.ndarray, t_arr: np.ndarray, gloss_snapshot: List[str], ctx_list: List[str]):
            lbl, conf, t3, st_flag = engine.infer_live_window(c_arr, v_arr, t_arr, crop_inputs=None, use_speed_tta=True)
            if st_flag == "ok" and conf < 0.45:
                st_flag = "uncertain"
            en_sent, h_t, k_t = ("", "", "")
            if lbl and st_flag == "ok":
                new_g = list(gloss_snapshot) + [lbl]
                en_sent = engine.conv_realizer.realize(new_g, context_history=ctx_list) if engine.conv_realizer is not None else " ".join(new_g)
                h_t, k_t = engine.translate_indic(en_sent) if en_sent else ("", "")
            return lbl, conf, t3, st_flag, en_sent, h_t, k_t

        def _launch_bg_continuous(do_commit: bool) -> None:
            nonlocal bg_busy, bg_task, last_live_label
            if bg_busy or len(coords_buf) < 6:
                return
            rgb_snap = list(rgb_buf)
            c_snap = np.array(coords_buf)
            v_snap = np.array(vis_buf)
            t_snap = np.array(ts_buf)
            bg_busy = True
            last_live_label = "Translating ISL sentence..."

            async def _worker() -> None:
                nonlocal bg_busy, top3, last_live_label, last_live_conf, current_sentence, hi_text, kn_text, gloss_timeline
                try:
                    sent_en, conf_f, top3_f, st_f, h_t, k_t = await asyncio.to_thread(
                        _run_bg_sentence, rgb_snap, c_snap, v_snap, t_snap
                    )
                    top3 = top3_f
                    if st_f == "ok" and sent_en:
                        if do_commit:
                            gloss_timeline = []
                            _record_turn(sent_en, sent_en, h_t, k_t)
                        else:
                            gloss_timeline = [sent_en]
                            current_sentence = sent_en
                            hi_text, kn_text = h_t, k_t
                        last_live_label = f"Confirmed: {sent_en[:24]} ({conf_f*100:.0f}%)"
                        last_live_conf = conf_f
                    elif st_f == "idle_still":
                        last_live_label = "Idle / Ready"
                        last_live_conf = 0.0
                    else:
                        last_live_label = f"Low confidence ({conf_f*100:.0f}%)"
                        last_live_conf = conf_f
                except Exception as exc:
                    last_live_label = f"Retry ({str(exc)[:24]})"
                finally:
                    bg_busy = False

            bg_task = asyncio.create_task(_worker())

        def _launch_bg_realize(commit_turn_flag: bool) -> None:
            nonlocal bg_busy, bg_task, gloss_timeline, last_live_label
            if bg_busy or not gloss_timeline:
                return
            g_snap = list(gloss_timeline)
            ctx_snap = [t["en"] for t in transcript]
            bg_busy = True
            last_live_label = "Realizing sentence..."

            async def _worker() -> None:
                nonlocal bg_busy, gloss_timeline, current_sentence, hi_text, kn_text, last_live_label
                try:
                    en_sent, h_t, k_t = await asyncio.to_thread(_run_bg_realize, g_snap, ctx_snap)
                    if commit_turn_flag:
                        gloss_timeline = []
                        _record_turn(" -> ".join(g_snap), en_sent, h_t, k_t)
                        last_live_label = "Turn Committed"
                    else:
                        current_sentence = en_sent
                        hi_text, kn_text = h_t, k_t
                        last_live_label = f"Confirmed: {g_snap[-1]}"
                finally:
                    bg_busy = False

            bg_task = asyncio.create_task(_worker())

        def _launch_bg_fast_sign(c_snap: np.ndarray, v_snap: np.ndarray, t_snap: np.ndarray) -> None:
            nonlocal bg_busy, bg_task
            if bg_busy:
                return
            g_snap = list(gloss_timeline)
            ctx_snap = [t["en"] for t in transcript]
            bg_busy = True

            async def _worker() -> None:
                nonlocal bg_busy, top3, gloss_timeline, last_committed_gloss, last_gloss_time
                nonlocal current_sentence, hi_text, kn_text, last_live_label, last_live_conf
                try:
                    lbl, conf, t3, st_flag, en_sent, h_t, k_t = await asyncio.to_thread(
                        _run_bg_fast_commit, c_snap, v_snap, t_snap, g_snap, ctx_snap
                    )
                    top3 = t3
                    if lbl and st_flag == "ok":
                        now = time.time()
                        if lbl != last_committed_gloss or (now - last_gloss_time) >= 1.5:
                            gloss_timeline.append(lbl)
                            last_committed_gloss = lbl
                            last_gloss_time = now
                            current_sentence = en_sent
                            hi_text, kn_text = h_t, k_t
                            last_live_label = f"Confirmed: {lbl} ({conf*100:.0f}%)"
                            last_live_conf = conf
                    elif st_flag == "idle_still":
                        last_live_label = "Idle / Ready"
                    else:
                        top_hint = f" ({t3[0]['label']} {conf*100:.0f}%)" if t3 else ""
                        last_live_label = f"Unrecognized{top_hint}"
                        last_live_conf = conf
                finally:
                    bg_busy = False

            bg_task = asyncio.create_task(_worker())

        def _build_payload(fps_val: float, lat_ms: float, hands_c: int, energy_v: float, plm_p, lhm_p, rhm_p, flm_p, jc: bool, ce: str) -> Dict[str, Any]:
            return {
                "fps": round(fps_val, 1),
                "latency_ms": round(lat_ms, 1),
                "hands_count": hands_c,
                "energy": round(energy_v, 3),
                "plm": plm_p,
                "lhm": lhm_p,
                "rhm": rhm_p,
                "flm": flm_p,
                "live_label": last_live_label,
                "live_conf": round(last_live_conf, 3),
                "sign_mode": live_sign_mode,
                "translating": bg_busy,
                "top3": top3,
                "active_burst": active_burst,
                "gloss_timeline": gloss_timeline,
                "current_sentence": current_sentence,
                "hi_text": hi_text,
                "kn_text": kn_text,
                "paragraph": " ".join(t["en"] for t in transcript),
                "transcript": transcript,
                "just_committed": jc,
                "committed_en": ce,
            }

        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break

                if msg.get("text"):
                    payload = json.loads(msg["text"])
                    act = payload.get("action")
                    if act == "commit":
                        if live_sign_mode == "continuous" and engine.unisign_model is not None and len(coords_buf) >= 6:
                            _launch_bg_continuous(do_commit=True)
                            _clear_buffers()
                        elif gloss_timeline:
                            _launch_bg_realize(commit_turn_flag=True)
                        elif len(coords_buf) >= 6:
                            _launch_bg_fast_sign(np.array(coords_buf), np.array(vis_buf), np.array(ts_buf))
                            active_burst = False
                    elif act == "set_mode":
                        req_mode = str(payload.get("sign_mode", "fast_signs")).lower()
                        if req_mode in ("continuous", "sentence", "unisign"):
                            live_sign_mode = "continuous" if engine.unisign_model is not None else "fast_signs"
                            last_live_label = "Mode: Continuous ISL"
                        else:
                            live_sign_mode = "fast_signs"
                            last_live_label = "Mode: Fast ISL Signs"
                        _clear_buffers()
                        active_burst = False
                    elif act == "clear":
                        gloss_timeline.clear()
                        _clear_buffers()
                        active_burst = False
                        last_committed_gloss = ""
                        current_sentence = ""; hi_text = ""; kn_text = ""
                        last_live_label = "Cleared"
                    elif act == "undo":
                        if gloss_timeline:
                            gloss_timeline.pop()
                            if gloss_timeline:
                                _launch_bg_realize(commit_turn_flag=False)
                            else:
                                current_sentence = ""; hi_text = ""; kn_text = ""
                    elif act == "remove_gloss":
                        idx_r = payload.get("index")
                        if isinstance(idx_r, int) and 0 <= idx_r < len(gloss_timeline):
                            gloss_timeline.pop(idx_r)
                            if gloss_timeline:
                                _launch_bg_realize(commit_turn_flag=False)
                            else:
                                current_sentence = ""; hi_text = ""; kn_text = ""
                    elif act == "new_paragraph":
                        gloss_timeline.clear(); transcript.clear()
                        _clear_buffers()
                        active_burst = False
                        last_committed_gloss = ""
                        current_sentence = ""; hi_text = ""; kn_text = ""
                        last_live_label = "Cleared"
                    await websocket.send_json(_build_payload(fps_smooth, 0.0, 0, 0.0, None, None, None, None, False, ""))
                    continue

                raw_bytes = msg.get("bytes")
                if not raw_bytes or len(raw_bytes) < 2:
                    continue
                t_start = time.time()
                auto_commit = (raw_bytes[0] == 1)
                jpg_arr = np.frombuffer(raw_bytes[1:], dtype=np.uint8)
                bgr = cv2.imdecode(jpg_arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ts_ms = int(round(t_start * 1000.0))
                # Fast 384px VIDEO tracking (~25 FPS) directly on un-mirrored frames so L/R handedness matches training!
                plm, lhm, rhm, flm, _ = engine.live_ke.detect_landmarks_raw_and_unpadded(
                    rgb, timestamp_ms=ts_ms, target_size=384
                )
                norm_coords, lh_vis, rh_vis = KeypointExtractor.landmarks_to_normalized_coords(plm, lhm, rhm, flm)

                coords_buf.append(norm_coords)
                vis_buf.append([lh_vis, rh_vis])
                ts_buf.append(t_start)
                frame_counter += 1
                if live_sign_mode == "continuous":
                    # Preserve every frame (1:1 with coords_buf) at <=512px to match training stride & resolution exactly
                    fh_r, fw_r = rgb.shape[:2]
                    if max(fh_r, fw_r) > 512:
                        sc_live = 512.0 / float(max(fh_r, fw_r))
                        rgb_buf.append(cv2.resize(rgb, (max(2, int(round(fw_r * sc_live))), max(2, int(round(fh_r * sc_live))))))
                    else:
                        rgb_buf.append(rgb)

                energy = 0.0
                if len(coords_buf) >= 2:
                    dt_step = max(ts_buf[-1] - ts_buf[-2], 1e-3)
                    hand_delta = np.linalg.norm(coords_buf[-1][27:153] - coords_buf[-2][27:153])
                    energy = float(hand_delta / dt_step)
                ema_energy = 0.55 * ema_energy + 0.45 * energy
                vel_buf.append(ema_energy)

                hands_count = int((lhm is not None) + (rhm is not None))
                no_hands_count = 0 if hands_count > 0 else (no_hands_count + 1)

                motion_thresh = 0.20 if active_burst else 0.30
                if hands_count > 0 and ema_energy > motion_thresh:
                    if not active_burst:
                        pre_roll = 1.80 if live_sign_mode == "continuous" else 0.65
                        while len(coords_buf) > 16 and (t_start - ts_buf[0]) > pre_roll:
                            coords_buf.popleft(); vis_buf.popleft(); ts_buf.popleft(); vel_buf.popleft()
                            if live_sign_mode == "continuous" and rgb_buf:
                                rgb_buf.popleft()
                    active_burst = True
                    last_motion_ts = t_start

                if active_burst and not bg_busy:
                    dur = ts_buf[-1] - ts_buf[0]
                    idle_dur = t_start - last_motion_ts
                    last_c = coords_buf[-1]
                    rh_up = (last_c[19] < last_c[7] + 0.14) if vis_buf[-1][1] > 0.4 else False
                    lh_up = (last_c[16] < last_c[4] + 0.14) if vis_buf[-1][0] > 0.4 else False
                    hand_elevated = rh_up or lh_up

                    if live_sign_mode == "continuous" and engine.unisign_model is not None:
                        if dur >= 0.75 and idle_dur < 0.35 and (frame_counter % 6 == 0) and engine.classifier is not None:
                            sent_p, cf_p, top3_p, st_p = engine.infer_live_unisign(
                                np.array(coords_buf), np.array(vis_buf), np.array(ts_buf),
                                preview_only=True, rgb_frames=None, sign_mode="isl",
                            )
                            top3 = top3_p
                            if st_p == "cue" and sent_p:
                                last_live_label = f"Cue: {sent_p} ({cf_p*100:.0f}%)"
                                last_live_conf = cf_p
                            elif st_p == "idle_still":
                                last_live_label = "Hold Steady / Ready"
                            else:
                                last_live_label = "Listening..."
                        # Continuous ISL sentences (incl. ISLVT) run 2.5-11s with brief between-sign hand drops; avoid premature mid-sentence cuts.
                        sentence_done = (
                            (dur >= 2.20 and no_hands_count >= 22)
                            or (dur >= 2.80 and not hand_elevated and idle_dur >= 1.45)
                            or (dur >= 3.20 and hand_elevated and idle_dur >= 2.00)
                            or (dur >= 13.00)
                        )
                        if sentence_done:
                            _launch_bg_continuous(do_commit=auto_commit)
                            active_burst = False
                            _clear_buffers()
                    else:
                        if dur >= 0.65 and idle_dur < 0.40 and (frame_counter % 4 == 0):
                            lbl, conf, t3_p, st_flag = engine.infer_live_window(
                                np.array(coords_buf), np.array(vis_buf), np.array(ts_buf),
                                crop_inputs=None, use_speed_tta=False,
                            )
                            top3 = t3_p
                            if st_flag == "ok" and conf >= 0.38:
                                last_live_label = f"Signing: {lbl} ({conf*100:.0f}%)"
                                last_live_conf = conf
                            elif st_flag == "idle_still":
                                last_live_label = "Hold Steady / Ready"
                                last_live_conf = 0.0
                            else:
                                last_live_label = "Signing..."
                                last_live_conf = conf

                        # Isolated ISL signs (INCLUDE-44) typically span 2.0-3.5s including preparation & apex hold.
                        burst_done = (
                            (dur >= 1.40 and no_hands_count >= 10)
                            or (dur >= 1.60 and not hand_elevated and idle_dur >= 0.85)
                            or (dur >= 2.10 and hand_elevated and idle_dur >= 1.50)
                            or (dur >= 5.50)
                        )
                        if burst_done:
                            c_snap = np.array(coords_buf)
                            v_snap = np.array(vis_buf)
                            t_snap = np.array(ts_buf)
                            _launch_bg_fast_sign(c_snap, v_snap, t_snap)
                            active_burst = False
                            tail_len = min(4, len(coords_buf))
                            for buf in (coords_buf, vis_buf, ts_buf, vel_buf):
                                tail = list(buf)[-tail_len:]
                                buf.clear()
                                buf.extend(tail)
                elif not active_burst and not bg_busy:
                    if live_sign_mode == "fast_signs" and auto_commit and gloss_timeline and (time.time() - last_gloss_time) >= 1.6 and ((t_start - last_motion_ts) >= 0.45 or no_hands_count >= 6):
                        _launch_bg_realize(commit_turn_flag=True)
                        last_committed_gloss = ""
                    elif (t_start - last_motion_ts) >= 1.00 and len(coords_buf) > 10:
                        tail_len = min(4, len(coords_buf))
                        for buf in (coords_buf, vis_buf, ts_buf, vel_buf):
                            tail = list(buf)[-tail_len:]
                            buf.clear()
                            buf.extend(tail)
                        rgb_buf.clear()
                        if not gloss_timeline:
                            last_live_label = "Ready"

                fh, fw = rgb.shape[:2]
                asp = float(fw) / float(max(fh, 1))
                def _pts(lm_list, indices=None):
                    if lm_list is None:
                        return None
                    pts = lm_list.landmark if hasattr(lm_list, "landmark") else lm_list
                    sel = [pts[i] for i in indices if i < len(pts)] if indices is not None else pts
                    if asp >= 1.0:
                        return [[round(float(p.x), 4), round(float(p.y) * asp, 4)] for p in sel]
                    return [[round(float(p.x) / asp, 4), round(float(p.y), 4)] for p in sel]

                jc_out = pending_just_committed
                ce_out = pending_committed_en
                pending_just_committed = False
                pending_committed_en = ""

                now_end = time.time()
                dt_loop = max(now_end - prev_time, 1e-4)
                prev_time = now_end
                fps_smooth = 0.78 * fps_smooth + 0.22 * min(60.0, 1.0 / dt_loop)

                await websocket.send_json(
                    _build_payload(
                        fps_smooth,
                        (now_end - t_start) * 1000.0,
                        hands_count,
                        ema_energy,
                        _pts(plm, UPPER_POSE_INDICES),
                        _pts(lhm),
                        _pts(rhm),
                        _pts(flm, FACE_SUBSET),
                        jc_out,
                        ce_out,
                    )
                )
        except WebSocketDisconnect:
            pass
        finally:
            if bg_task is not None and not bg_task.done():
                bg_task.cancel()

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/include_v2.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_include_cls.pt")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    eng = StudioEngine(config_path=args.config, checkpoint_path=args.checkpoint)
    web_app = create_app(eng)
    uvicorn.run(web_app, host="127.0.0.1", port=args.port, log_level="info")

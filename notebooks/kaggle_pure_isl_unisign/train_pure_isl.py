"""Standalone Kaggle P100 script (v5 Zero-Extraction Fast Pure-ISL): Uni-Sign (ST-GCN + mT5-base + LoRA).

Uses pre-extracted MediaPipe Holistic iSign keypoints hosted on Kaggle so 0.0 hours of GPU quota
are spent on pose extraction, fitting cleanly inside ~1.5-2.0 hours on NvidiaTeslaP100 (16 GB VRAM):
  - dassatya/isign-dataset: pre-extracted (T, 300) = (T, 75, 4) [pose 33 + L-hand 21 + R-hand 21]
  - daskoushik/isltranslate: pre-extracted (T, 543, 3) + confidences + iSign_data.csv (125K labels)
  - inferno12123/isign-stage2-20k: clean video-disjoint train.csv / val.csv / test.csv splits

Zero OpenASL / ASL weights are loaded, and training uses exact MediaPipe 4-part normalization
matching local Web Studio's 25-30 FPS MediaPipe live camera & video pipeline (`mediapipe542_to_unisign_parts`).
"""

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def pip_install_deps() -> None:
    """Install lightweight ST-GCN + LoRA + evaluation deps inside Kaggle."""
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    pkgs = [
        "einops==0.8.2",
        "timm>=1.0.9",
        "peft>=0.18.0",
        "sacrebleu",
        "rouge-score",
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkgs)
    unisign_dir = Path("/tmp/Uni-Sign")
    if not unisign_dir.exists():
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/ZechengLi19/Uni-Sign.git", str(unisign_dir)]
        )
    if str(unisign_dir) not in sys.path:
        sys.path.insert(0, str(unisign_dir))


def crop_scale_unisign(motion: np.ndarray, thr: float = 0.3) -> Tuple[np.ndarray, float]:
    """Normalize body pose (T, 9, 3) into [-1, 1] bounding box matching Uni-Sign & local Studio."""
    result = motion.copy()
    valid_coords = motion[motion[..., 2] > thr][:, :2]
    if len(valid_coords) < 4:
        return np.zeros(motion.shape, dtype=np.float32), 0.0
    xmin, xmax = float(valid_coords[:, 0].min()), float(valid_coords[:, 0].max())
    ymin, ymax = float(valid_coords[:, 1].min()), float(valid_coords[:, 1].max())
    scale = max(xmax - xmin, ymax - ymin)
    if scale <= 1e-6:
        return np.zeros(motion.shape, dtype=np.float32), 0.0
    xs = (xmin + xmax - scale) / 2.0
    ys = (ymin + ymax - scale) / 2.0
    result[..., :2] = (motion[..., :2] - np.array([xs, ys], dtype=np.float32)) / scale
    result[..., :2] = (result[..., :2] - 0.5) * 2.0
    result = np.clip(result, -1.0, 1.0)
    result[result[..., 2] <= thr] = 0.0
    return result.astype(np.float32), float(scale)


def mediapipe_holistic_to_unisign_parts(
    pose_xy: np.ndarray,
    pose_cf: np.ndarray,
    lh_xy: np.ndarray,
    lh_cf: np.ndarray,
    rh_xy: np.ndarray,
    rh_cf: np.ndarray,
    face_xy: Optional[np.ndarray] = None,
    face_cf: Optional[np.ndarray] = None,
    max_length: int = 80,
    is_train: bool = False,
) -> Dict[str, torch.Tensor]:
    """Convert raw MediaPipe Holistic pose/hands/(face) sequences into Uni-Sign 4-part tensors."""
    t_len = len(pose_xy)
    if t_len == 0:
        return {
            "body": torch.zeros((1, 9, 3), dtype=torch.float32),
            "left": torch.zeros((1, 21, 3), dtype=torch.float32),
            "right": torch.zeros((1, 21, 3), dtype=torch.float32),
            "face_all": torch.zeros((1, 18, 3), dtype=torch.float32),
        }

    # Temporal stride to ~10-12.5 Hz + speed jitter during training
    if is_train and t_len > 12:
        target_t = int(round(min(max_length, max(8, (t_len // 2) * float(np.random.uniform(0.82, 1.18))))))
    else:
        target_t = min(max_length, max(6, t_len // 2 if t_len > max_length else t_len))
    if target_t != t_len:
        idx = np.linspace(0, t_len - 1, target_t).round().astype(int)
        pose_xy, pose_cf = pose_xy[idx], pose_cf[idx]
        lh_xy, lh_cf = lh_xy[idx], lh_cf[idx]
        rh_xy, rh_cf = rh_xy[idx], rh_cf[idx]
        if face_xy is not None:
            face_xy, face_cf = face_xy[idx], face_cf[idx]
        t_len = target_t

    # Mild aspect-ratio + spatial noise augmentation in training for webcam/video invariance
    if is_train:
        ar = float(np.random.uniform(0.85, 1.18))
        pose_xy = pose_xy.copy()
        lh_xy = lh_xy.copy()
        rh_xy = rh_xy.copy()
        pose_xy[..., 0] *= ar
        lh_xy[..., 0] *= ar
        rh_xy[..., 0] *= ar
        if face_xy is not None:
            face_xy = face_xy.copy()
            face_xy[..., 0] *= ar

    # 9-point Uni-Sign body: [nose(0), L_ear(7), R_ear(8), L_sh(11), R_sh(12), L_elb(13), R_elb(14), L_wri(15), R_wri(16)]
    body_idx = [0, 7, 8, 11, 12, 13, 14, 15, 16]
    b_xy = pose_xy[:, body_idx, :2].astype(np.float32)
    b_cf = pose_cf[:, body_idx].astype(np.float32)
    body_norm, scale = crop_scale_unisign(np.concatenate([b_xy, b_cf[..., None]], axis=-1), thr=0.3)

    def _hand(h_xy: np.ndarray, h_cf: np.ndarray) -> np.ndarray:
        rel = h_xy - h_xy[:, 0:1, :]
        # Zero-padded hands in MediaPipe have zero norm across joints
        present = (np.abs(h_xy).sum(axis=(1, 2)) > 1e-4) & (h_cf.mean(axis=1) > 0.25)
        cf = np.where(present[:, None], np.clip(h_cf, 0.35, 1.0), 0.0)
        out = np.concatenate([rel, cf[..., None]], axis=-1).astype(np.float32)
        if scale <= 1e-6:
            return np.zeros_like(out)
        out[..., :2] = np.clip(out[..., :2] / scale, -1.0, 1.0)
        out[out[..., 2] <= 0.3] = 0.0
        return out

    left_norm = _hand(lh_xy, lh_cf)
    right_norm = _hand(rh_xy, rh_cf)

    # 18-point face: matches local Studio's 9 jawline (R_ear->chin->L_ear) + 8 outer lips + nose center
    face_out_xy = np.zeros((t_len, 18, 2), dtype=np.float32)
    face_out_cf = np.zeros((t_len, 18), dtype=np.float32)
    use_face = (face_xy is not None) and (not is_train or float(np.random.rand()) > 0.35)
    if use_face and face_xy is not None and face_xy.shape[1] >= 468:
        nose = pose_xy[:, 0, :2]
        # Outer lip MediaPipe 468 indices matching FACE_LIPS[0,2,5,8,10,12,16,18] = [61,40,39,0,267,269,291,314]
        lip_mp = [61, 40, 39, 0, 267, 269, 291, 314]
        face_out_xy[:, 9:17] = face_xy[:, lip_mp, :2] - nose[:, None, :]
        # Jawline interpolated R_ear(pose 8) -> chin(face 152) -> L_ear(pose 7)
        r_ear = pose_xy[:, 8, :2]
        l_ear = pose_xy[:, 7, :2]
        chin = face_xy[:, 152, :2]
        ts = np.linspace(0.0, 1.0, 5, dtype=np.float32)[:, None]
        for k_i in range(5):
            face_out_xy[:, k_i] = (1.0 - ts[k_i]) * r_ear + ts[k_i] * chin - nose
        for k_i in range(1, 5):
            face_out_xy[:, 4 + k_i] = (1.0 - ts[k_i]) * chin + ts[k_i] * l_ear - nose
        face_out_xy[:, 17] = 0.0
        f_ok = (np.abs(face_xy[:, 152, :2]).sum(axis=-1) > 1e-4)
        face_out_cf[f_ok, :] = 0.9
    face_out = np.concatenate([face_out_xy, face_out_cf[..., None]], axis=-1).astype(np.float32)
    if scale <= 1e-6:
        face_out = np.zeros_like(face_out)
    else:
        face_out[..., :2] = np.clip(face_out[..., :2] / scale, -1.0, 1.0)
        face_out[face_out[..., 2] <= 0.3] = 0.0

    return {
        "body": torch.from_numpy(body_norm),
        "left": torch.from_numpy(left_norm),
        "right": torch.from_numpy(right_norm),
        "face_all": torch.from_numpy(face_out),
    }


def load_pose_item(path_str: str, kind: str, max_length: int = 80, is_train: bool = False) -> Dict[str, torch.Tensor]:
    """Load pre-extracted MediaPipe keypoints from either dassatya .npy (T,300) or daskoushik .pkl (T,543,3)."""
    if kind == "npy300":
        arr = np.load(path_str).astype(np.float32)
        t = len(arr)
        pts = arr.reshape(t, 75, 4)
        pose_xy, pose_cf = pts[:, :33, :2], pts[:, :33, 3]
        lh_xy, lh_cf = pts[:, 33:54, :2], pts[:, 33:54, 3]
        rh_xy, rh_cf = pts[:, 54:75, :2], pts[:, 54:75, 3]
        return mediapipe_holistic_to_unisign_parts(
            pose_xy, pose_cf, lh_xy, lh_cf, rh_xy, rh_cf,
            face_xy=None, face_cf=None, max_length=max_length, is_train=is_train,
        )
    with open(path_str, "rb") as fp:
        obj = pickle.load(fp)
    kp = np.asarray(obj["keypoints"], dtype=np.float32)
    cf = np.asarray(obj["confidences"], dtype=np.float32)
    return mediapipe_holistic_to_unisign_parts(
        kp[:, :33, :2], cf[:, :33],
        kp[:, 501:522, :2], cf[:, 501:522],
        kp[:, 522:543, :2], cf[:, 522:543],
        face_xy=kp[:, 33:501, :2], face_cf=cf[:, 33:501],
        max_length=max_length, is_train=is_train,
    )


def index_kaggle_pose_files() -> Tuple[Dict[str, Tuple[str, str]], Dict[str, str], Optional[Path]]:
    """Discover all pre-extracted .pkl (543-pt) and .npy (300-pt) files and CSV labels under /kaggle/input."""
    uid_to_file: Dict[str, Tuple[str, str]] = {}
    uid_to_text: Dict[str, str] = {}
    split_root: Optional[Path] = None

    inp = Path("/kaggle/input")
    # Index .npy first, then let .pkl (richer 543-pt face+pose+hands) override when both exist
    for p in inp.rglob("*.npy"):
        uid_to_file[p.stem] = (str(p), "npy300")
    for p in inp.rglob("*.pkl"):
        uid_to_file[p.stem] = (str(p), "pkl543")

    for csv_p in inp.rglob("*.csv"):
        name = csv_p.name.lower()
        if name in ("isign_data.csv", "isltranslate.csv", "train.csv", "val.csv", "test.csv"):
            try:
                df = pd.read_csv(csv_p)
                if {"uid", "text"}.issubset(df.columns):
                    for u, t in zip(df["uid"], df["text"]):
                        su, st = str(u).strip(), str(t).strip()
                        if su and st and st.lower() != "nan":
                            uid_to_text[su] = st
                if name == "train.csv" and (csv_p.parent / "val.csv").exists():
                    split_root = csv_p.parent
            except Exception as e:
                print(f"[Warn] Failed reading {csv_p}: {e}", flush=True)
    return uid_to_file, uid_to_text, split_root


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=str, default="/kaggle/working")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr-pose", type=float, default=6e-4)
    parser.add_argument("--lr-lora", type=float, default=3e-4)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=500)
    args = parser.parse_args()

    pip_install_deps()
    from peft import LoraConfig, TaskType, get_peft_model
    from stgcn_layers import Graph, get_stgcn_chain
    from transformers import MT5Config, MT5ForConditionalGeneration, T5Tokenizer
    import sacrebleu
    from rouge_score import rouge_scorer

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        print(f"[GPU] count={torch.cuda.device_count()} | {torch.cuda.get_device_name(0)} | VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB", flush=True)

    uid_to_file, uid_to_text, split_root = index_kaggle_pose_files()
    n_pkl = sum(1 for _, k in uid_to_file.values() if k == "pkl543")
    n_npy = sum(1 for _, k in uid_to_file.values() if k == "npy300")
    print(f"[Index] Indexed pose clips={len(uid_to_file)} (pkl543={n_pkl}, npy300={n_npy}), labels={len(uid_to_text)}, split_root={split_root}", flush=True)

    # Build clean video-disjoint splits (preferring stage2-20k train/val/test when present + extra disjoint clips into train)
    train_items: List[Tuple[str, str, str, str]] = []
    val_items: List[Tuple[str, str, str, str]] = []
    test_items: List[Tuple[str, str, str, str]] = []
    heldout_vids = set()

    if split_root is not None:
        val_df = pd.read_csv(split_root / "val.csv")
        test_df = pd.read_csv(split_root / "test.csv")
        train_df = pd.read_csv(split_root / "train.csv")
        for df, dst in ((val_df, val_items), (test_df, test_items)):
            for _, r in df.iterrows():
                u, t = str(r["uid"]).strip(), str(r["text"]).strip()
                heldout_vids.add(u.split("--")[0].split("-")[0])
                if u in uid_to_file and t:
                    p, k = uid_to_file[u]
                    dst.append((u, p, k, t))
        seen = {x[0] for x in val_items} | {x[0] for x in test_items}
        for _, r in train_df.iterrows():
            u, t = str(r["uid"]).strip(), str(r["text"]).strip()
            if u in uid_to_file and u not in seen and t:
                p, k = uid_to_file[u]
                train_items.append((u, p, k, t))
                seen.add(u)
        # Add any extra daskoushik/dassatya labeled clips whose video root isn't in val/test!
        for u, (p, k) in uid_to_file.items():
            if u in seen or u not in uid_to_text:
                continue
            vid_root = u.split("--")[0].split("-")[0]
            if vid_root in heldout_vids:
                continue
            train_items.append((u, p, k, uid_to_text[u]))
            seen.add(u)
    else:
        # Video-grouped 90/5/5 split fallback
        vids: Dict[str, List[Tuple[str, str, str, str]]] = {}
        for u, (p, k) in uid_to_file.items():
            if u in uid_to_text:
                vr = u.split("--")[0].split("-")[0]
                vids.setdefault(vr, []).append((u, p, k, uid_to_text[u]))
        keys = sorted(vids.keys())
        rng = np.random.RandomState(42)
        rng.shuffle(keys)
        n_v = len(keys)
        for idx_k, k_root in enumerate(keys):
            if idx_k < int(0.05 * n_v):
                test_items.extend(vids[k_root])
            elif idx_k < int(0.10 * n_v):
                val_items.extend(vids[k_root])
            else:
                train_items.extend(vids[k_root])

    print(f"[Splits] train={len(train_items)}, val={len(val_items)}, test={len(test_items)}", flush=True)
    if len(train_items) < 100:
        raise RuntimeError("Too few matched pose/text training items found!")

    class PreExtractedISLDataset(Dataset):
        def __init__(self, items: List[Tuple[str, str, str, str]], is_train: bool = True):
            self.items = items
            self.is_train = is_train

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int):
            uid, path_s, kind, text = self.items[idx]
            try:
                parts = load_pose_item(path_s, kind, max_length=72, is_train=self.is_train)
            except Exception:
                parts = {
                    "body": torch.zeros((8, 9, 3), dtype=torch.float32),
                    "left": torch.zeros((8, 21, 3), dtype=torch.float32),
                    "right": torch.zeros((8, 21, 3), dtype=torch.float32),
                    "face_all": torch.zeros((8, 18, 3), dtype=torch.float32),
                }
            return uid, parts, text

    def collate_fn(batch):
        max_t = max(b[1]["body"].shape[0] for b in batch)
        bs = len(batch)
        modes = ("body", "left", "right", "face_all")
        out_src = {m: torch.zeros((bs, max_t, batch[0][1][m].shape[1], 3), dtype=torch.float32) for m in modes}
        mask = torch.zeros((bs, max_t), dtype=torch.long)
        texts = []
        for i, (_, parts, txt) in enumerate(batch):
            tl = parts["body"].shape[0]
            for m in modes:
                out_src[m][i, :tl] = parts[m]
            mask[i, :tl] = 1
            texts.append(txt)
        out_src["attention_mask"] = mask
        return out_src, {"gt_sentence": texts}

    class PureISLUniSign(nn.Module):
        """Pure-ISL Uni-Sign: fresh ST-GCN pose encoder + pretrained google/mt5-base + PEFT LoRA."""

        def __init__(self, mt5_name: str = "google/mt5-base"):
            super().__init__()
            self.modes = ["body", "left", "right", "face_all"]
            self.graph, adj_list = {}, []
            self.proj_linear = nn.ModuleDict()
            for m in self.modes:
                self.graph[m] = Graph(layout=m, strategy="distance", max_hop=1)
                adj_list.append(torch.tensor(self.graph[m].A, dtype=torch.float32, requires_grad=False))
                self.proj_linear[m] = nn.Linear(3, 64)

            self.gcn_modules = nn.ModuleDict()
            self.fusion_gcn_modules = nn.ModuleDict()
            ks = adj_list[0].size(0)
            for i, m in enumerate(self.modes):
                self.gcn_modules[m], fdim = get_stgcn_chain(64, "spatial", (1, ks), adj_list[i].clone(), True)
                self.fusion_gcn_modules[m], _ = get_stgcn_chain(fdim, "temporal", (5, ks), adj_list[i].clone(), True)

            self.gcn_modules["left"] = self.gcn_modules["right"]
            self.fusion_gcn_modules["left"] = self.fusion_gcn_modules["right"]
            self.proj_linear["left"] = self.proj_linear["right"]

            self.part_para = nn.Parameter(torch.zeros(256 * 4))
            self.pose_proj = nn.Linear(256 * 4, 768)

            self.mt5_tokenizer = T5Tokenizer.from_pretrained(mt5_name, legacy=False)
            mt5_cfg = MT5Config.from_pretrained(mt5_name)
            mt5_cfg.tie_word_embeddings = False
            base_mt5 = MT5ForConditionalGeneration.from_pretrained(mt5_name, config=mt5_cfg)
            if not hasattr(base_mt5, "_prepare_encoder_decoder_kwargs_for_generation") and hasattr(base_mt5, "_prepare_text_encoder_decoder_kwargs_for_generation"):
                base_mt5._prepare_encoder_decoder_kwargs_for_generation = base_mt5._prepare_text_encoder_decoder_kwargs_for_generation
            for p in base_mt5.parameters():
                p.requires_grad = False
            lora_cfg = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.05,
                target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
            )
            self.mt5_model = get_peft_model(base_mt5, lora_cfg)

        def encode_pose(self, src_input: Dict[str, Any]):
            feats = []
            body_feat = None
            for part in self.modes:
                x = self.proj_linear[part](src_input[part].float()).permute(0, 3, 1, 2)
                g = self.gcn_modules[part](x)
                if part == "body":
                    body_feat = g
                else:
                    if part == "left":
                        g = g + body_feat[..., -2][..., None].detach()
                    elif part == "right":
                        g = g + body_feat[..., -1][..., None].detach()
                    else:
                        g = g + body_feat[..., 0][..., None].detach()
                g = self.fusion_gcn_modules[part](g)
                feats.append(g.mean(-1).transpose(1, 2))

            embeds = self.pose_proj(torch.cat(feats, dim=-1) + self.part_para)
            bs = embeds.size(0)
            prompt = ["Translate sign language video to English: "] * bs
            tok = self.mt5_tokenizer(prompt, padding="longest", truncation=True, return_tensors="pt").to(embeds.device)
            p_emb = self.mt5_model.get_encoder().embed_tokens(tok["input_ids"])
            inputs_embeds = torch.cat([p_emb, embeds.to(dtype=p_emb.dtype)], dim=1)
            attn = torch.cat([tok["attention_mask"], src_input["attention_mask"].to(embeds.device)], dim=1)
            return inputs_embeds, attn

        def forward(self, src_input: Dict[str, Any], tgt_input: Dict[str, List[str]]):
            inputs_embeds, attn = self.encode_pose(src_input)
            tgt = self.mt5_tokenizer(
                tgt_input["gt_sentence"], return_tensors="pt", padding=True, truncation=True, max_length=64
            )
            labels = tgt["input_ids"].to(inputs_embeds.device)
            labels[labels == self.mt5_tokenizer.pad_token_id] = -100
            out = self.mt5_model(inputs_embeds=inputs_embeds, attention_mask=attn, labels=labels, return_dict=True)
            loss_fct = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=-100)
            return loss_fct(out["logits"].view(-1, out["logits"].size(-1)).float(), labels.view(-1))

        @torch.no_grad()
        def generate_text(self, src_input: Dict[str, Any], max_new_tokens: int = 56, num_beams: int = 4):
            inputs_embeds, attn = self.encode_pose(src_input)
            seqs = self.mt5_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
            return [t.strip() for t in self.mt5_tokenizer.batch_decode(seqs, skip_special_tokens=True)]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = PureISLUniSign("google/mt5-base").to(device)

    pose_params, lora_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (lora_params if "mt5_model" in n else pose_params).append(p)

    optimizer = torch.optim.AdamW(
        [{"params": pose_params, "lr": args.lr_pose}, {"params": lora_params, "lr": args.lr_lora}],
        weight_decay=0.01,
    )

    train_loader = DataLoader(PreExtractedISLDataset(train_items, is_train=True), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    val_loader = DataLoader(PreExtractedISLDataset(val_items[: args.eval_samples], is_train=False), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)
    test_loader = DataLoader(PreExtractedISLDataset(test_items, is_train=False), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)

    total_steps = max(1, (len(train_loader) // args.grad_accum) * args.epochs)
    warmup = max(1, int(0.06 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: (s / warmup) if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))),
    )

    def evaluate(loader):
        model.eval()
        hyps, refs = [], []
        for src, tgt in loader:
            for k in ("body", "left", "right", "face_all", "attention_mask"):
                src[k] = src[k].to(device, non_blocking=True)
            hyps.extend(model.generate_text(src))
            refs.extend(tgt["gt_sentence"])
        bleu4 = sacrebleu.corpus_bleu(hyps, [refs]).score
        chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rouge_l = float(np.mean([scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)])) * 100.0
        return {"bleu_4": round(bleu4, 2), "rouge_l": round(rouge_l, 2), "chrf": round(chrf, 2), "samples": list(zip(refs[:6], hyps[:6]))}

    best_score = -1.0
    history = []
    ckpt_path = work_dir / "unisign_pure_isl_best.pt"
    t_start = time.time()
    # Stay safely inside remaining ~3.0h Kaggle GPU budget
    max_train_secs = 2.4 * 3600.0
    for ep in range(1, args.epochs + 1):
        if ep > 1 and (time.time() - t_start) > max_train_secs:
            print(f"[Budget] Stopping before epoch {ep} to leave margin for final test evaluation.", flush=True)
            break
        t_ep = time.time()
        model.train()
        optimizer.zero_grad()
        running = 0.0
        for step, (src, tgt) in enumerate(train_loader, start=1):
            for k in ("body", "left", "right", "face_all", "attention_mask"):
                src[k] = src[k].to(device, non_blocking=True)
            loss = model(src, tgt) / args.grad_accum
            loss.backward()
            running += float(loss.item()) * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        metrics = evaluate(val_loader)
        metrics["epoch"] = ep
        metrics["train_loss"] = round(running / max(1, len(train_loader)), 4)
        metrics["epoch_mins"] = round((time.time() - t_ep) / 60.0, 1)
        history.append({k: v for k, v in metrics.items() if k != "samples"})
        print(
            f"[Epoch {ep}/{args.epochs}] ({metrics['epoch_mins']}m) loss={metrics['train_loss']:.4f} "
            f"val_BLEU4={metrics['bleu_4']} val_ROUGEL={metrics['rouge_l']} val_chrF={metrics['chrf']}",
            flush=True,
        )
        score = metrics["bleu_4"] + 0.3 * metrics["rouge_l"]
        if score > best_score or not ckpt_path.exists():
            best_score = score
            pose_keys = ("proj_linear.", "gcn_modules.", "fusion_gcn_modules.", "part_para", "pose_proj.")
            sd = model.state_dict()
            torch.save(
                {
                    "pose_state": {k: v.detach().cpu() for k, v in sd.items() if k.startswith(pose_keys)},
                    "lora_state": {k: v.detach().cpu() for k, v in sd.items() if "lora_" in k},
                    "meta": {
                        "epoch": ep,
                        "metrics": metrics,
                        "lora_r": args.lora_r,
                        "lora_alpha": args.lora_alpha,
                        "init": "pure_isl_mt5_base",
                        "pose_format": "mediapipe",
                        "train_n": len(train_items),
                    },
                },
                ckpt_path,
            )
            print(f"  -> Saved Pure-ISL checkpoint ({ckpt_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict({**ck["pose_state"], **ck["lora_state"]}, strict=False)
    test_metrics = evaluate(test_loader)
    report = {"val_history": history, "test_full": test_metrics, "splits": {"train": len(train_items), "val": len(val_items), "test": len(test_items)}}
    (work_dir / "pure_isl_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[FINAL TEST]", json.dumps({k: v for k, v in test_metrics.items() if k != "samples"}), flush=True)
    for r, h in test_metrics.get("samples", []):
        print(f"  REF: {r}\n  HYP: {h}", flush=True)


if __name__ == "__main__":
    main()

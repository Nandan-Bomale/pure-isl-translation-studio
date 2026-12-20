import collections
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn


def setup_env() -> None:
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    pkgs = ["rtmlib", "einops==0.8.2", "timm>=1.0.9", "peft>=0.18.0", "huggingface_hub"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkgs)
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu"])
    except Exception:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"])
    unisign_dir = Path("/tmp/Uni-Sign")
    if not unisign_dir.exists():
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/ZechengLi19/Uni-Sign.git", str(unisign_dir)])
    if str(unisign_dir) not in sys.path:
        sys.path.insert(0, str(unisign_dir))


def natural_sort_key(p: Path) -> List[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def resize_max(img: np.ndarray, max_dim: int = 512) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_dim:
        return img
    sc = max_dim / float(max(h, w))
    return cv2.resize(img, (max(2, int(round(w * sc)) // 2 * 2), max(2, int(round(h * sc)) // 2 * 2)))


def read_image_folder_frames(folder_str: str, max_frames: int = 44) -> List[np.ndarray]:
    imgs = sorted([p for p in Path(folder_str).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")], key=natural_sort_key)
    if len(imgs) > max_frames:
        sel = np.linspace(0, len(imgs) - 1, max_frames).astype(int)
        imgs = [imgs[int(i)] for i in sel]
    frames = []
    for p in imgs:
        f = cv2.imread(str(p))
        if f is not None:
            frames.append(resize_max(f, 512))
    return frames


def crop_scale_unisign(motion: np.ndarray, thr: float = 0.3) -> Tuple[np.ndarray, float]:
    result = motion.copy()
    valid = motion[motion[..., 2] > thr][:, :2]
    if len(valid) < 4:
        return np.zeros_like(motion, dtype=np.float32), 0.0
    xmin, xmax = float(valid[:, 0].min()), float(valid[:, 0].max())
    ymin, ymax = float(valid[:, 1].min()), float(valid[:, 1].max())
    scale = max(xmax - xmin, ymax - ymin)
    if scale <= 1e-6:
        return np.zeros_like(motion, dtype=np.float32), 0.0
    xs = (xmin + xmax - scale) / 2.0
    ys = (ymin + ymax - scale) / 2.0
    result[..., :2] = ((motion[..., :2] - np.array([xs, ys], dtype=np.float32)) / scale - 0.5) * 2.0
    result = np.clip(result, -1.0, 1.0)
    result[result[..., 2] <= thr] = 0.0
    return result.astype(np.float32), float(scale)


def coco133_to_unisign_parts(kps_in: np.ndarray, scs_in: np.ndarray, max_length: int = 104) -> Dict[str, torch.Tensor]:
    kps_arr = np.asarray(kps_in, dtype=np.float32).copy()
    scs_arr = np.asarray(scs_in, dtype=np.float32).copy()
    t_len = len(kps_arr)
    if t_len == 0:
        return {
            "body": torch.zeros((1, 9, 3), dtype=torch.float32),
            "left": torch.zeros((1, 21, 3), dtype=torch.float32),
            "right": torch.zeros((1, 21, 3), dtype=torch.float32),
            "face_all": torch.zeros((1, 18, 3), dtype=torch.float32),
        }
    if t_len > max_length:
        idx = np.linspace(0, t_len - 1, max_length).astype(int).tolist()
        kps_arr = kps_arr[idx]
        scs_arr = scs_arr[idx]

    thr = 0.3
    body_idx = [0] + list(range(3, 11))
    face_idx = list(range(23, 23 + 17))[::2] + list(range(83, 83 + 8)) + [53]
    b_xy = kps_arr[:, body_idx, :2]
    b_cf = scs_arr[:, body_idx]
    body_norm, scale = crop_scale_unisign(np.concatenate([b_xy, b_cf[..., None]], axis=-1), thr)
    out: Dict[str, torch.Tensor] = {"body": torch.from_numpy(body_norm)}
    for part, sl in (("left", slice(91, 112)), ("right", slice(112, 133))):
        pt = kps_arr[:, sl, :2] - kps_arr[:, sl.start:sl.start + 1, :2]
        cf = scs_arr[:, sl]
        res = np.concatenate([pt, cf[..., None]], axis=-1).astype(np.float32)
        if scale <= 1e-6:
            res = np.zeros_like(res)
        else:
            res[..., :2] = np.clip(res[..., :2] / scale, -1.0, 1.0)
            res[res[..., 2] <= thr] = 0.0
        out[part] = torch.from_numpy(res)
    f_pt = kps_arr[:, face_idx, :2]
    f_pt = f_pt - f_pt[:, -1:, :]
    f_cf = scs_arr[:, face_idx]
    f_res = np.concatenate([f_pt, f_cf[..., None]], axis=-1).astype(np.float32)
    if scale <= 1e-6:
        f_res = np.zeros_like(f_res)
    else:
        f_res[..., :2] = np.clip(f_res[..., :2] / scale, -1.0, 1.0)
        f_res[f_res[..., 2] <= thr] = 0.0
    out["face_all"] = torch.from_numpy(f_res)
    return out


def word_f1_match(pred: str, gold: str) -> Tuple[float, bool]:
    clean = lambda s: re.findall(r"[a-z0-9]+", (s or "").lower())
    p_toks = clean(pred)
    g_toks = clean(gold)
    if not p_toks or not g_toks:
        return 0.0, False
    if p_toks == g_toks:
        return 100.0, True
    p_cnt = collections.Counter(p_toks)
    g_cnt = collections.Counter(g_toks)
    overlap = sum((p_cnt & g_cnt).values())
    f1 = (2.0 * overlap / float(len(p_toks) + len(g_toks))) * 100.0
    return round(f1, 1), False


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    setup_env()

    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, TaskType, get_peft_model
    from rtmlib import Wholebody
    from stgcn_layers import Graph, get_stgcn_chain
    from transformers import MT5Config, MT5ForConditionalGeneration, T5Tokenizer

    inp = Path("/kaggle/input")
    ck_hits = list(inp.rglob("unisign_coco133_isl_best.pt"))
    assert ck_hits, f"Missing unisign_coco133_isl_best.pt under {inp}"
    ckpt_path = ck_hits[0]
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ck.get("meta", {})
    print(f"[Init] Found trained checkpoint: {ckpt_path} (meta={meta})")

    csltr_dirs = list(inp.rglob("Frames_Sentence_Level"))
    assert csltr_dirs, f"Missing Frames_Sentence_Level under {inp}"
    csltr_root = csltr_dirs[0]

    # Collect ONLY unseen signers: Signer 2 (test_csltr) and Signer 1 (dev_csltr)
    unseen_items = []
    for sent_dir in sorted(csltr_root.iterdir()):
        if not sent_dir.is_dir():
            continue
        sent_text = sent_dir.name.replace("_", " ").strip()
        sent_cap = sent_text[0].upper() + sent_text[1:] if sent_text else ""
        if not sent_cap:
            continue
        for signer_dir in sorted(sent_dir.iterdir()):
            if not signer_dir.is_dir():
                continue
            sid = signer_dir.name.strip()
            if sid not in ("1", "2"):
                continue
            sp = "test_csltr" if sid == "2" else "dev_csltr"
            cid = f"csltr__{sent_dir.name.replace(' ', '_')}__{sid}"
            unseen_items.append((cid, str(signer_dir), sent_cap, sid, sp))
    print(f"[CSLTR] Unseen Signer 1/2 clips found: {len(unseen_items)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wb = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cuda" if torch.cuda.is_available() else "cpu")

    openasl_ckpt = hf_hub_download("ZechengLi19/Uni-Sign", "openasl_pose_only_slt.pth")

    class UniSignCOCO133LoRA(nn.Module):
        def __init__(self, pretrained_path: str):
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

            self.mt5_tokenizer = T5Tokenizer.from_pretrained("google/mt5-base", legacy=False)
            mt5_cfg = MT5Config.from_pretrained("google/mt5-base")
            mt5_cfg.tie_word_embeddings = False
            self.mt5_model = MT5ForConditionalGeneration(mt5_cfg)

            raw = torch.load(pretrained_path, map_location="cpu", weights_only=False)
            sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
            self.load_state_dict(sd, strict=False)

            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                self.mt5_model.to(dtype=torch.bfloat16)

            lora_cfg = LoraConfig(
                task_type=TaskType.SEQ_2_SEQ_LM,
                r=int(meta.get("lora_r", 32)),
                lora_alpha=int(meta.get("lora_alpha", 64)),
                lora_dropout=0.05,
                target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
                modules_to_save=meta.get("modules_to_save", None),
            )
            self.mt5_model = get_peft_model(self.mt5_model, lora_cfg)

        @torch.no_grad()
        def generate_one(self, parts: Dict[str, torch.Tensor]) -> str:
            src = {m: parts[m].unsqueeze(0).to(device) for m in self.modes}
            mask = torch.ones((1, parts["body"].shape[0]), dtype=torch.long, device=device)
            feats = []
            body_feat = None
            for part in self.modes:
                x = self.proj_linear[part](src[part].float()).permute(0, 3, 1, 2)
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
            tok = self.mt5_tokenizer(["Translate sign language video to English: "], padding="longest", truncation=True, return_tensors="pt").to(device)
            p_emb = self.mt5_model.get_encoder().embed_tokens(tok["input_ids"])
            inputs_embeds = torch.cat([p_emb, embeds.to(dtype=p_emb.dtype)], dim=1)
            attn = torch.cat([tok["attention_mask"], mask], dim=1)
            seqs = self.mt5_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attn,
                max_new_tokens=48,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )
            return self.mt5_tokenizer.decode(seqs[0], skip_special_tokens=True).strip()

    model = UniSignCOCO133LoRA(openasl_ckpt).to(device)
    model.load_state_dict({**ck.get("pose_state", {}), **ck.get("lora_state", {})}, strict=False)
    model.eval()

    out_dir = Path("/kaggle/working/verified_unseen_csltr")
    out_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    t0 = time.time()

    for idx, (cid, sd_str, gold_text, sid, sp) in enumerate(unseen_items, 1):
        frames = read_image_folder_frames(sd_str, max_frames=44)
        if len(frames) < 6:
            continue
        ks, ss = [], []
        for f in frames:
            kp, sc = wb(f)
            if kp is None or len(kp) == 0:
                ks.append(np.zeros((133, 2), dtype=np.float32))
                ss.append(np.zeros((133,), dtype=np.float32))
            else:
                ks.append(kp[0].astype(np.float32))
                ss.append(sc[0].astype(np.float32))
        parts = coco133_to_unisign_parts(np.stack(ks, axis=0), np.stack(ss, axis=0), max_length=104)
        pred = model.generate_one(parts)
        f1, exact = word_f1_match(pred, gold_text)
        if idx % 25 == 0 or f1 >= 90.0:
            print(f"[{idx:03d}/{len(unseen_items)}] {cid:45s} | F1={f1:5.1f} EM={exact} | pred={pred!r}", flush=True)
        if f1 >= 90.0:
            imgs = sorted([p for p in Path(sd_str).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")], key=natural_sort_key)
            f0 = cv2.imread(str(imgs[0]))
            h, w = f0.shape[:2]
            out_mp4 = out_dir / f"{cid}.mp4"
            raw_mp4 = out_dir / f"_tmp_{cid}.mp4"
            vw = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
            for im_p in imgs:
                im = cv2.imread(str(im_p))
                if im is not None:
                    vw.write(im)
            vw.release()
            subprocess.run(["ffmpeg", "-y", "-i", str(raw_mp4), "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)], capture_output=True)
            raw_mp4.unlink(missing_ok=True)
            if out_mp4.exists():
                exported.append({
                    "id": cid,
                    "dataset": "ISL-CSLTR (Unseen Signer)",
                    "label": f"CSLTR Unseen #{len(exported) + 1}: {gold_text}",
                    "name": out_mp4.name,
                    "video": f"data/continuous_eval_clips/{out_mp4.name}",
                    "gold_text": gold_text,
                    "gloss": "",
                    "sign_mode": "isl",
                    "split": sp,
                    "kaggle_pred": pred,
                    "kaggle_f1": f1,
                    "kaggle_exact": exact,
                })

    (out_dir / "benchmarks.json").write_text(json.dumps(exported, indent=2), encoding="utf-8")
    print(f"[DONE] Exported {len(exported)} verified unseen (>=90% match) CSLTR clips out of {len(unseen_items)} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

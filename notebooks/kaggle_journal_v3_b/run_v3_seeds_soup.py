"""Journal v3 Part B: 3-Seed Stability, Uniform Model Soup, Session-Disjoint Generalization,
Paired Bootstrap 95% CIs / p-values, and Balanced Unseen HD Gallery Export.

Mounts:
  - cloudxvi/isl-extract-coco133-cache (64-frame COCO-133 pose cache + dual splits)
  - cloudxvi/isl-journal-v3-baselines-ablations (Part A results + dev-selected winner_use_gloss)
  - Raw 3 Pure-ISL datasets (used ONLY at the very end to export crisp 720p H.264 unseen test MP4s)

Produces:
  - unisign_pure_isl_v3_soup.pt : Best final Pure-ISL checkpoint (dev-selected among Soup, Soup+BN, or best seed)
  - journal_v3_results.json     : Unified master JSON (baselines, ablations, 3 seeds mean+-std, Soup,
                                  session-disjoint test, paired bootstrap CIs & p-values, error taxonomy)
  - verified_unseen_hd_v3/      : Unseen test HD .mp4 clips (>=90% Word F1, >=1.5s) across ALL 3 corpora!
"""

import argparse
import collections
import gc
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

SEEDS = [42, 101, 2026]
MAIN_EPOCHS = 24
BATCH_SIZE = 8
GRAD_ACCUM = 2
LORA_R = 32
LORA_ALPHA = 64
LR_POSE = 4.0e-4
LR_LORA = 2.5e-4
MAX_POSE_LEN = 104
PROMPT_EN = "Translate Indian Sign Language video to English: "
PROMPT_GLOSS = "Transcribe Indian Sign Language video to ISL gloss: "
LAMBDA_GLOSS = 0.35
POSE_PREFIXES = ("proj_linear.", "gcn_modules.", "fusion_gcn_modules.", "part_para", "pose_proj.")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_env() -> None:
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    pkgs = ["einops==0.8.2", "timm>=1.0.9", "peft>=0.18.0", "sacrebleu", "rouge-score", "huggingface_hub"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkgs)
    unisign_dir = Path("/tmp/Uni-Sign")
    if not unisign_dir.exists():
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/ZechengLi19/Uni-Sign.git", str(unisign_dir)])
    if str(unisign_dir) not in sys.path:
        sys.path.insert(0, str(unisign_dir))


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


def coco133_to_unisign_parts(kps_in: np.ndarray, scs_in: np.ndarray, max_length: int = MAX_POSE_LEN, is_train: bool = False) -> Dict[str, torch.Tensor]:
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
    if is_train and t_len >= 10:
        if float(np.random.rand()) < 0.55:
            c0 = np.random.randint(0, max(1, int(0.08 * t_len) + 1))
            c1 = np.random.randint(0, max(1, int(0.08 * t_len) + 1))
            if t_len - c0 - c1 >= 8:
                kps_arr, scs_arr = kps_arr[c0:t_len - c1], scs_arr[c0:t_len - c1]
                t_len = len(kps_arr)
        factor = float(np.random.uniform(0.78, 1.25))
        new_t = max(8, min(max_length, int(round(t_len * factor))))
        if new_t != t_len:
            idx = np.linspace(0, t_len - 1, new_t).round().astype(int)
            kps_arr, scs_arr, t_len = kps_arr[idx], scs_arr[idx], new_t
        kps_arr[..., 0] *= float(np.random.uniform(0.86, 1.16))
        if float(np.random.rand()) < 0.5:
            ang = math.radians(float(np.random.uniform(-6.0, 6.0)))
            ca, sa = math.cos(ang), math.sin(ang)
            cx, cy = float(kps_arr[..., 0].mean()), float(kps_arr[..., 1].mean())
            dx, dy = kps_arr[..., 0] - cx, kps_arr[..., 1] - cy
            kps_arr[..., 0], kps_arr[..., 1] = cx + dx * ca - dy * sa, cy + dx * sa + dy * ca
        if float(np.random.rand()) < 0.7:
            kps_arr += np.random.normal(0.0, 0.85, size=kps_arr.shape).astype(np.float32)
        if float(np.random.rand()) < 0.4:
            scs_arr[np.random.rand(t_len) < 0.08] = 0.0
    if t_len > max_length:
        idx = np.linspace(0, t_len - 1, max_length).astype(int).tolist()
        kps_arr, scs_arr = kps_arr[idx], scs_arr[idx]
    thr = 0.3
    body_idx = [0] + list(range(3, 11))
    face_idx = list(range(23, 23 + 17))[::2] + list(range(83, 83 + 8)) + [53]
    body_norm, scale = crop_scale_unisign(np.concatenate([kps_arr[:, body_idx, :2], scs_arr[:, body_idx][..., None]], axis=-1), thr)
    out = {"body": torch.from_numpy(body_norm)}
    for part, sl in (("left", slice(91, 112)), ("right", slice(112, 133))):
        pt = kps_arr[:, sl, :2] - kps_arr[:, sl.start:sl.start + 1, :2]
        res = np.concatenate([pt, scs_arr[:, sl][..., None]], axis=-1).astype(np.float32)
        if scale <= 1e-6:
            res = np.zeros_like(res)
        else:
            res[..., :2] = np.clip(res[..., :2] / scale, -1.0, 1.0)
            res[res[..., 2] <= thr] = 0.0
        out[part] = torch.from_numpy(res)
    f_pt = kps_arr[:, face_idx, :2]
    f_res = np.concatenate([f_pt - f_pt[:, -1:, :], scs_arr[:, face_idx][..., None]], axis=-1).astype(np.float32)
    if scale <= 1e-6:
        f_res = np.zeros_like(f_res)
    else:
        f_res[..., :2] = np.clip(f_res[..., :2] / scale, -1.0, 1.0)
        f_res[f_res[..., 2] <= thr] = 0.0
    out["face_all"] = torch.from_numpy(f_res)
    return out


def word_f1(pred: str, gold: str) -> Tuple[float, bool]:
    clean = lambda s: re.findall(r"[a-z0-9]+", (s or "").lower())
    p_toks, g_toks = clean(pred), clean(gold)
    if not p_toks or not g_toks:
        return 0.0, False
    if p_toks == g_toks:
        return 100.0, True
    ov = sum((collections.Counter(p_toks) & collections.Counter(g_toks)).values())
    return round((2.0 * ov / float(len(p_toks) + len(g_toks))) * 100.0, 1), False


def compute_metrics(hyps: List[str], refs: List[str], split_name: str, sacrebleu_mod, rouge_sc) -> Dict[str, Any]:
    if not refs:
        return {"split": split_name, "count": 0}
    bleu = sacrebleu_mod.corpus_bleu(hyps, [refs])
    chrf = sacrebleu_mod.corpus_chrf(hyps, [refs]).score
    rl = float(np.mean([rouge_sc.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)])) * 100.0
    f1s, ems = [], []
    for r, h in zip(refs, hyps):
        fv, ev = word_f1(h, r)
        f1s.append(fv); ems.append(1.0 if ev else 0.0)
    return {
        "split": split_name,
        "count": len(refs),
        "bleu_1": round(float(bleu.precisions[0]), 2),
        "bleu_2": round(float(bleu.precisions[1]), 2),
        "bleu_3": round(float(bleu.precisions[2]), 2),
        "bleu_4": round(float(bleu.score), 2),
        "rouge_l": round(rl, 2),
        "chrf": round(float(chrf), 2),
        "word_f1": round(float(np.mean(f1s)), 2),
        "exact_match": round(float(np.mean(ems)) * 100.0, 2),
    }


def paired_bootstrap(preds_a: List[Dict[str, Any]], preds_b: List[Dict[str, Any]], sacrebleu_mod, rouge_sc, n_boot: int = 1000, seed: int = 42) -> Dict[str, Any]:
    """Paired bootstrap 95% CIs and two-sided p-values comparing system A vs system B on identical clip_ids."""
    mb = {p["clip_id"]: p for p in preds_b}
    common = [p for p in preds_a if p["clip_id"] in mb]
    n = len(common)
    if n < 5:
        return {"n": n}
    refs = [p["ref"] for p in common]
    ha = [p["hyp"] for p in common]
    hb = [mb[p["clip_id"]]["hyp"] for p in common]
    fa = np.array([float(p["word_f1"]) for p in common])
    fb = np.array([float(mb[p["clip_id"]]["word_f1"]) for p in common])
    ea = np.array([100.0 if p["exact"] else 0.0 for p in common])
    eb = np.array([100.0 if mb[p["clip_id"]]["exact"] else 0.0 for p in common])
    rla = np.array([rouge_sc.score(r, h)["rougeL"].fmeasure * 100.0 for r, h in zip(refs, ha)])
    rlb = np.array([rouge_sc.score(r, h)["rougeL"].fmeasure * 100.0 for r, h in zip(refs, hb)])

    rng = np.random.default_rng(seed)
    diffs = {"bleu_4": [], "chrf": [], "rouge_l": [], "word_f1": [], "exact_match": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs["word_f1"].append(float(fa[idx].mean() - fb[idx].mean()))
        diffs["exact_match"].append(float(ea[idx].mean() - eb[idx].mean()))
        diffs["rouge_l"].append(float(rla[idx].mean() - rlb[idx].mean()))
        r_s = [refs[i] for i in idx]
        a_s = [ha[i] for i in idx]
        b_s = [hb[i] for i in idx]
        diffs["bleu_4"].append(float(sacrebleu_mod.corpus_bleu(a_s, [r_s]).score - sacrebleu_mod.corpus_bleu(b_s, [r_s]).score))
        diffs["chrf"].append(float(sacrebleu_mod.corpus_chrf(a_s, [r_s]).score - sacrebleu_mod.corpus_chrf(b_s, [r_s]).score))

    out: Dict[str, Any] = {"n": n}
    obs = {
        "word_f1": float(fa.mean() - fb.mean()),
        "exact_match": float(ea.mean() - eb.mean()),
        "rouge_l": float(rla.mean() - rlb.mean()),
        "bleu_4": float(sacrebleu_mod.corpus_bleu(ha, [refs]).score - sacrebleu_mod.corpus_bleu(hb, [refs]).score),
        "chrf": float(sacrebleu_mod.corpus_chrf(ha, [refs]).score - sacrebleu_mod.corpus_chrf(hb, [refs]).score),
    }
    for k, arr in diffs.items():
        v = np.asarray(arr)
        p_pos = float((v <= 0).mean())
        p_neg = float((v >= 0).mean())
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))
        out[k] = {
            "delta": round(obs[k], 2),
            "ci95_low": round(float(np.percentile(v, 2.5)), 2),
            "ci95_high": round(float(np.percentile(v, 97.5)), 2),
            "p_value": round(p_two, 4),
        }
    return out


def average_state_dicts(states: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Uniform Model Soup averaging across seeds (keeps integer counters like num_batches_tracked intact)."""
    avg: Dict[str, torch.Tensor] = {}
    keys = list(states[0].keys())
    for k in keys:
        t0 = states[0][k]
        if t0.is_floating_point():
            acc = sum(s[k].float() for s in states) / float(len(states))
            avg[k] = acc.to(dtype=t0.dtype)
        else:
            avg[k] = t0.clone()
    return avg


def export_h264_mp4(src_path: str, dst_path: Path, max_dim: int = 720) -> bool:
    if not Path(src_path).exists():
        return False
    vf = f"scale='if(gt(iw,ih),min({max_dim},iw),-2)':'if(gt(iw,ih),-2,min({max_dim},ih))'"
    cmd = ["ffmpeg", "-y", "-i", src_path, "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", "25", "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(dst_path)]
    r = subprocess.run(cmd, capture_output=True)
    return r.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 2000


def error_taxonomy(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
    buckets = {"exact_100": 0, "minor_75_99": 0, "partial_40_74": 0, "low_1_39": 0, "miss_0": 0}
    for e in examples:
        f1 = float(e["word_f1"])
        if e["exact"]:
            buckets["exact_100"] += 1
        elif f1 >= 75.0:
            buckets["minor_75_99"] += 1
        elif f1 >= 40.0:
            buckets["partial_40_74"] += 1
        elif f1 > 0.0:
            buckets["low_1_39"] += 1
        else:
            buckets["miss_0"] += 1
    tot = max(1, len(examples))
    return {"counts": buckets, "pcts": {k: round(100.0 * v / tot, 2) for k, v in buckets.items()}, "n": len(examples)}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-setup", action="store_true")
    parser.add_argument("--jobs", default="")
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args()

    if not args.skip_setup:
        setup_env()
    else:
        unisign_dir = Path("/tmp/Uni-Sign")
        if str(unisign_dir) not in sys.path:
            sys.path.insert(0, str(unisign_dir))
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, TaskType, get_peft_model
    from stgcn_layers import Graph, get_stgcn_chain
    from transformers import MT5Config, MT5ForConditionalGeneration, T5Tokenizer
    import sacrebleu
    from rouge_score import rouge_scorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp = Path("/kaggle/input")
    work = Path("/kaggle/working")
    work.mkdir(parents=True, exist_ok=True)

    # Load reusable COCO-133 pose cache
    npz_hits = list(inp.rglob("coco133_hd_cache.npz"))
    meta_hits = list(inp.rglob("cache_metadata.json"))
    audit_hits = list(inp.rglob("dataset_audit.json"))
    assert npz_hits and meta_hits, "Pose cache missing!"
    meta = json.loads(meta_hits[0].read_text(encoding="utf-8"))
    ds_audit = json.loads(audit_hits[0].read_text(encoding="utf-8")) if audit_hits else {}
    z = np.load(npz_hits[0])
    kps_all, scs_all, offsets = z["kps"], z["scs"], z["offsets"]
    pose_map = {rec["clip_id"]: (kps_all[int(offsets[i]):int(offsets[i + 1])], scs_all[int(offsets[i]):int(offsets[i + 1])]) for i, rec in enumerate(meta)}
    print(f"[Cache] Loaded {len(meta)} clips", flush=True)

    # Load Part A results (dev-selected winner_use_gloss!)
    part_a_hits = list(inp.rglob("v3_ablations_results.json"))
    part_a = json.loads(part_a_hits[0].read_text(encoding="utf-8")) if part_a_hits else {}
    use_gloss = bool(part_a.get("winner_use_gloss", True))
    use_grad_ckpt = bool(part_a.get("meta", {}).get("use_grad_ckpt", False))
    print(f"[Config] dev-selected use_gloss={use_gloss} | use_grad_ckpt={use_grad_ckpt}", flush=True)

    rouge_sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    openasl_ckpt = hf_hub_download("ZechengLi19/Uni-Sign", "openasl_pose_only_slt.pth")

    class CacheISLDataset(Dataset):
        def __init__(self, rows: List[Dict[str, Any]], is_train: bool = False):
            self.rows = rows; self.is_train = is_train
        def __len__(self): return len(self.rows)
        def __getitem__(self, idx):
            r = self.rows[idx]
            return r, coco133_to_unisign_parts(*pose_map[r["clip_id"]], max_length=MAX_POSE_LEN, is_train=self.is_train)

    def collate_fn(batch):
        max_t = max(b[1]["body"].shape[0] for b in batch)
        bs = len(batch)
        modes = ("body", "left", "right", "face_all")
        out_src = {m: torch.zeros((bs, max_t, batch[0][1][m].shape[1], 3), dtype=torch.float32) for m in modes}
        mask = torch.zeros((bs, max_t), dtype=torch.long)
        for i, (_, parts) in enumerate(batch):
            tl = parts["body"].shape[0]
            for m in modes:
                out_src[m][i, :tl] = parts[m]
            mask[i, :tl] = 1
        out_src["attention_mask"] = mask
        return out_src, [b[0] for b in batch]

    class UniSignV3(nn.Module):
        def __init__(self):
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
            raw = torch.load(openasl_ckpt, map_location="cpu", weights_only=False)
            self.load_state_dict(raw["model"] if isinstance(raw, dict) and "model" in raw else raw, strict=False)
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                self.mt5_model.to(dtype=torch.bfloat16)
            for p in self.mt5_model.parameters():
                p.requires_grad = False
            lora_cfg = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.10, target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"])
            self.mt5_model = get_peft_model(self.mt5_model, lora_cfg)
            if use_grad_ckpt:
                try:
                    self.mt5_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    self.mt5_model.gradient_checkpointing_enable()
                self.mt5_model.enable_input_require_grads()

        def encode_pose_embeds(self, src_input: Dict[str, Any]) -> torch.Tensor:
            feats, body_feat = [], None
            for part in self.modes:
                x = self.proj_linear[part](src_input[part].float()).permute(0, 3, 1, 2)
                g = self.gcn_modules[part](x)
                if part == "body":
                    body_feat = g
                elif part == "left":
                    g = g + body_feat[..., -2][..., None].detach()
                elif part == "right":
                    g = g + body_feat[..., -1][..., None].detach()
                else:
                    g = g + body_feat[..., 0][..., None].detach()
                g = self.fusion_gcn_modules[part](g)
                feats.append(g.mean(-1).transpose(1, 2))
            return self.pose_proj(torch.cat(feats, dim=-1) + self.part_para)

        def build_prompted(self, embeds: torch.Tensor, pose_mask: torch.Tensor, prompt_str: str):
            tok = self.mt5_tokenizer([prompt_str] * embeds.size(0), padding="longest", truncation=True, return_tensors="pt").to(embeds.device)
            p_emb = self.mt5_model.get_encoder().embed_tokens(tok["input_ids"])
            return torch.cat([p_emb, embeds.to(dtype=p_emb.dtype)], dim=1), torch.cat([tok["attention_mask"], pose_mask.to(embeds.device)], dim=1)

        def seq_loss(self, embeds, pose_mask, texts, prompt_str, ls=0.08):
            ie, attn = self.build_prompted(embeds, pose_mask, prompt_str)
            tgt = self.mt5_tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
            labels = tgt["input_ids"].to(ie.device)
            labels[labels == self.mt5_tokenizer.pad_token_id] = -100
            out = self.mt5_model(inputs_embeds=ie, attention_mask=attn, labels=labels, return_dict=True)
            return nn.CrossEntropyLoss(label_smoothing=ls, ignore_index=-100)(out["logits"].view(-1, out["logits"].size(-1)).float(), labels.view(-1))

        @torch.no_grad()
        def generate_text(self, src_input, prompt_str=PROMPT_EN, num_beams=4, max_new_tokens=48):
            embeds = self.encode_pose_embeds(src_input)
            ie, attn = self.build_prompted(embeds, src_input["attention_mask"], prompt_str)
            seqs = self.mt5_model.generate(inputs_embeds=ie, attention_mask=attn, max_new_tokens=max_new_tokens, num_beams=num_beams, early_stopping=True, no_repeat_ngram_size=3)
            return [t.strip() for t in self.mt5_tokenizer.batch_decode(seqs, skip_special_tokens=True)]

    @torch.no_grad()
    def eval_model(model, rows, split_name, prompt_str=PROMPT_EN, target_key="text", num_beams=4):
        if not rows:
            return {"split": split_name, "count": 0}, []
        model.eval()
        dl = DataLoader(CacheISLDataset(rows, is_train=False), batch_size=8, shuffle=False, collate_fn=collate_fn)
        hyps, refs, recs = [], [], []
        for src, rlist in dl:
            for k in ("body", "left", "right", "face_all", "attention_mask"):
                src[k] = src[k].to(device)
            hyps.extend(model.generate_text(src, prompt_str=prompt_str, num_beams=num_beams))
            refs.extend([r[target_key] for r in rlist])
            recs.extend(rlist)
        m = compute_metrics(hyps, refs, split_name, sacrebleu, rouge_sc)
        ex = [{
            "clip_id": r["clip_id"], "source": r["source"], "video_path": r["video_path"],
            "w": r["w"], "h": r["h"], "dur": r["dur"], "is_multiword": r.get("is_multiword", True),
            "gloss": r.get("gloss", ""), "ref": rf, "hyp": hp,
            "word_f1": word_f1(hp, rf)[0], "exact": word_f1(hp, rf)[1],
        } for r, rf, hp in zip(recs, refs, hyps)]
        return m, ex

    def eval_all_splits(model, split_col: str, eval_gloss: bool = False):
        dev_r = [r for r in meta if r[split_col].startswith("dev_")]
        test_r = [r for r in meta if r[split_col].startswith("test_")]
        m_all, ex_all = eval_model(model, test_r, "test_overall", num_beams=4)
        sm = {"test_overall": m_all}
        for nm, fn in [
            ("test_sentences_only", lambda e: e["is_multiword"]),
            ("test_biswajit", lambda e: e["source"] == "biswajit"),
            ("test_csltr_hd", lambda e: e["source"] == "csltr_hd"),
            ("test_islvt", lambda e: e["source"] == "islvt"),
        ]:
            sel = [e for e in ex_all if fn(e)]
            sm[nm] = compute_metrics([e["hyp"] for e in sel], [e["ref"] for e in sel], nm, sacrebleu, rouge_sc)
        m_dev, _ = eval_model(model, dev_r, "dev_all", num_beams=4)
        sm["dev_all"] = m_dev
        gm = None
        if eval_gloss:
            gl_te = [r for r in test_r if r.get("has_gold_gloss") and r.get("gloss")]
            gm, _ = eval_model(model, gl_te, "test_gloss_all", prompt_str=PROMPT_GLOSS, target_key="gloss", num_beams=4)
        return sm, ex_all, gm

    def train_one(tag: str, seed: int, split_col: str, epochs: int):
        seed_all(seed)
        t0_all = time.time()
        tr_r = [r for r in meta if r[split_col] == "train"]
        dev_r = [r for r in meta if r[split_col].startswith("dev_")]
        model = UniSignV3().to(device)
        src_counts = collections.Counter(r["source"] for r in tr_r)
        mix = {"biswajit": 0.30, "csltr_hd": 0.42, "islvt": 0.28}
        sw = [mix.get(r["source"], 0.25) / max(1, src_counts.get(r["source"], 1)) for r in tr_r]
        dl = DataLoader(CacheISLDataset(tr_r, is_train=True), batch_size=BATCH_SIZE, sampler=WeightedRandomSampler(sw, num_samples=len(tr_r), replacement=True), collate_fn=collate_fn)
        pose_p, lora_p = [], []
        for n, p in model.named_parameters():
            if p.requires_grad:
                (pose_p if n.startswith(POSE_PREFIXES) else lora_p).append(p)
        opt = torch.optim.AdamW([{"params": pose_p, "lr": LR_POSE}, {"params": lora_p, "lr": LR_LORA}], weight_decay=0.02)
        tot_steps = epochs * max(1, math.ceil(len(dl) / GRAD_ACCUM))
        warmup = max(10, int(0.08 * tot_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: (s / warmup) if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, tot_steps - warmup)))))

        best_comb, best_ep, best_sd = -1.0, 0, None
        hist = []
        for ep in range(1, epochs + 1):
            t0 = time.time(); model.train(); opt.zero_grad(set_to_none=True)
            tot_l, nb = 0.0, 0
            for step, (src, rlist) in enumerate(dl, 1):
                for k in ("body", "left", "right", "face_all", "attention_mask"):
                    src[k] = src[k].to(device)
                embeds = model.encode_pose_embeds(src)
                loss = model.seq_loss(embeds, src["attention_mask"], [r["text"] for r in rlist], PROMPT_EN, ls=0.08)
                if use_gloss:
                    gl_i = [i for i, r in enumerate(rlist) if r.get("has_gold_gloss") and r.get("gloss")]
                    if gl_i:
                        it = torch.tensor(gl_i, dtype=torch.long, device=device)
                        loss = loss + LAMBDA_GLOSS * model.seq_loss(embeds.index_select(0, it), src["attention_mask"].index_select(0, it), [rlist[i]["gloss"] for i in gl_i], PROMPT_GLOSS, ls=0.05)
                (loss / GRAD_ACCUM).backward()
                tot_l += float(loss.item()); nb += 1
                if step % GRAD_ACCUM == 0 or step == len(dl):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            avg_l = tot_l / max(1, nb)
            if ep in (6, 12, 16, 20, epochs):
                m_dev, _ = eval_model(model, dev_r, "dev_all", num_beams=1)
                comb = 0.45 * m_dev["word_f1"] + 0.35 * m_dev["rouge_l"] + 0.20 * m_dev["exact_match"]
                print(f"  [{tag} ep {ep:02d}/{epochs}] loss={avg_l:.4f} | DEV F1={m_dev['word_f1']} RL={m_dev['rouge_l']} B4={m_dev['bleu_4']} EM={m_dev['exact_match']}% ({time.time()-t0:.1f}s)", flush=True)
                hist.append({"epoch": ep, "loss": round(avg_l, 4), "dev_all": m_dev})
                if comb > best_comb:
                    best_comb, best_ep = comb, ep
                    sd = model.state_dict()
                    best_sd = {k: v.detach().cpu().clone() for k, v in sd.items() if k.startswith(POSE_PREFIXES) or "lora_" in k}
            else:
                print(f"  [{tag} ep {ep:02d}/{epochs}] loss={avg_l:.4f} ({time.time()-t0:.1f}s)", flush=True)
        model.load_state_dict(best_sd, strict=False)
        sm, ex, gm = eval_all_splits(model, split_col, eval_gloss=use_gloss)
        print(f"[DONE {tag}] best_ep={best_ep} ALL: EM={sm['test_overall']['exact_match']}% F1={sm['test_overall']['word_f1']} B4={sm['test_overall']['bleu_4']} RL={sm['test_overall']['rouge_l']} chrF={sm['test_overall']['chrf']} ({time.time()-t0_all:.0f}s)", flush=True)
        del model, opt, sched
        gc.collect(); torch.cuda.empty_cache()
        return best_sd, {"seed": seed, "best_epoch": best_ep, "elapsed_s": round(time.time() - t0_all, 1), "metrics": sm, "gloss_metrics": gm, "history": hist, "test_predictions": [{k: v for k, v in e.items() if k != "video_path"} for e in ex]}

    # Worker mode (spawned per GPU on T4 x2)
    if args.jobs:
        out_w = Path(args.out_dir)
        out_w.mkdir(parents=True, exist_ok=True)
        for spec in [s.strip() for s in args.jobs.split(",") if s.strip()]:
            kind, sd_s = spec.split(":")
            sd_v = int(sd_s)
            if kind == "main":
                st, info = train_one(f"Seed-{sd_v}", sd_v, "split_main", MAIN_EPOCHS)
                torch.save(st, out_w / f"state_main_{sd_v}.pt")
                (out_w / f"info_main_{sd_v}.json").write_text(json.dumps(info), encoding="utf-8")
            elif kind == "session":
                _, info = train_one(f"Session-Disjoint-{sd_v}", sd_v, "split_session", MAIN_EPOCHS)
                (out_w / f"info_session_{sd_v}.json").write_text(json.dumps(info), encoding="utf-8")
        print(f"[Worker DONE] jobs={args.jobs}", flush=True)
        return

    # 1. Train 3 independent seeds + Session-Disjoint run (parallelized cleanly across T4 x2!)
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[Orchestrator] Detected {n_gpu} GPU(s)", flush=True)
    sess_run = None
    if n_gpu >= 2:
        # Pre-warm HF cache before spawning dual-GPU worker subprocesses (avoids download races)
        _ = T5Tokenizer.from_pretrained("google/mt5-base", legacy=False)
        _ = MT5Config.from_pretrained("google/mt5-base")
        wtmp = work / "_wtmp"
        if wtmp.exists():
            shutil.rmtree(wtmp, ignore_errors=True)
        wtmp.mkdir(parents=True, exist_ok=True)
        script_p = str(Path(__file__).resolve())
        env0 = dict(os.environ); env0["CUDA_VISIBLE_DEVICES"] = "0"
        env1 = dict(os.environ); env1["CUDA_VISIBLE_DEVICES"] = "1"
        print("[Orchestrator] Launching parallel T4 x2 workers: GPU0=(Seed 42, 101) | GPU1=(Seed 2026, Session-Disjoint 42)", flush=True)
        p0 = subprocess.Popen([sys.executable, script_p, "--skip-setup", "--jobs", "main:42,main:101", "--out-dir", str(wtmp)], env=env0)
        p1 = subprocess.Popen([sys.executable, script_p, "--skip-setup", "--jobs", "main:2026,session:42", "--out-dir", str(wtmp)], env=env1)
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Dual-GPU worker failed! rc0={rc0}, rc1={rc1}")
        seed_states = [torch.load(wtmp / f"state_main_{s}.pt", map_location="cpu", weights_only=False) for s in SEEDS]
        seed_runs = [json.loads((wtmp / f"info_main_{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
        sess_run = json.loads((wtmp / "info_session_42.json").read_text(encoding="utf-8"))
        shutil.rmtree(wtmp, ignore_errors=True)
    else:
        seed_states = []
        seed_runs = []
        for sd_val in SEEDS:
            st, info = train_one(f"Seed-{sd_val}", sd_val, "split_main", MAIN_EPOCHS)
            seed_states.append(st)
            seed_runs.append(info)

    # Aggregate 3-seed mean +- std
    seed_summary = {}
    for sp in ("test_overall", "test_sentences_only", "test_biswajit", "test_csltr_hd", "test_islvt", "dev_all"):
        seed_summary[sp] = {}
        for mk in ("exact_match", "word_f1", "bleu_4", "rouge_l", "chrf"):
            vals = [sr["metrics"][sp][mk] for sr in seed_runs]
            seed_summary[sp][mk] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals, ddof=1)), 2), "values": vals}
    print(f"[3-Seed Summary] test_overall={seed_summary['test_overall']}", flush=True)

    # 2. Evaluate Model Soup (raw uniform average + BN-recalibrated average) vs best single seed on DEV_ALL
    soup_sd_raw = average_state_dicts(seed_states)
    model = UniSignV3().to(device)
    model.load_state_dict(soup_sd_raw, strict=False)
    sm_soup_raw, ex_soup_raw, gm_soup_raw = eval_all_splits(model, "split_main", eval_gloss=use_gloss)
    dev_score = lambda m: 0.45 * m["word_f1"] + 0.35 * m["rouge_l"] + 0.20 * m["exact_match"]
    print(f"[Soup-Raw] DEV={sm_soup_raw['dev_all']} | TEST={sm_soup_raw['test_overall']}", flush=True)

    # Optional BN recalibration pass (1 epoch forward-only, zero gradients) on training poses
    tr_main = [r for r in meta if r["split_main"] == "train"]
    bn_dl = DataLoader(CacheISLDataset(tr_main, is_train=False), batch_size=16, shuffle=False, collate_fn=collate_fn)
    model.eval()
    for mod in model.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            mod.reset_running_stats()
            mod.train()
    with torch.no_grad():
        for src, _ in bn_dl:
            for k in ("body", "left", "right", "face_all", "attention_mask"):
                src[k] = src[k].to(device)
            _ = model.encode_pose_embeds(src)
    sd_bn = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.startswith(POSE_PREFIXES) or "lora_" in k}
    sm_soup_bn, ex_soup_bn, gm_soup_bn = eval_all_splits(model, "split_main", eval_gloss=use_gloss)
    print(f"[Soup-BN]  DEV={sm_soup_bn['dev_all']} | TEST={sm_soup_bn['test_overall']}", flush=True)

    # Pick final shipped checkpoint STRICTLY by dev_all score!
    candidates = [
        ("model_soup_raw", dev_score(sm_soup_raw["dev_all"]), soup_sd_raw, sm_soup_raw, ex_soup_raw, gm_soup_raw),
        ("model_soup_bn", dev_score(sm_soup_bn["dev_all"]), sd_bn, sm_soup_bn, ex_soup_bn, gm_soup_bn),
    ]
    best_idx = int(np.argmax([dev_score(sr["metrics"]["dev_all"]) for sr in seed_runs]))
    # Note: keep single-seed option only if Soup is clearly worse on dev
    cand_best = max(candidates, key=lambda c: c[1])
    if dev_score(seed_runs[best_idx]["metrics"]["dev_all"]) > cand_best[1] + 0.5:
        final_choice = f"single_seed_{SEEDS[best_idx]}"
        final_sd = seed_states[best_idx]
        final_sm = seed_runs[best_idx]["metrics"]
        final_gm = seed_runs[best_idx]["gloss_metrics"]
        model.load_state_dict(final_sd, strict=False)
        _, final_ex = eval_model(model, [r for r in meta if r["split_main"].startswith("test_")], "test_overall", num_beams=4)
    else:
        final_choice, _, final_sd, final_sm, final_ex, final_gm = cand_best
    print(f"[FINAL SELECTED ON DEV] {final_choice} -> test_overall={final_sm['test_overall']}", flush=True)

    ckpt_out = work / "unisign_pure_isl_v3_soup.pt"
    torch.save({
        "pose_state": {k: v for k, v in final_sd.items() if k.startswith(POSE_PREFIXES)},
        "lora_state": {k: v for k, v in final_sd.items() if "lora_" in k},
        "meta": {
            "version": "journal_v3",
            "selected_variant": final_choice,
            "seeds": SEEDS,
            "epochs": MAIN_EPOCHS,
            "max_frames": int(ds_audit.get("max_frames", 64)),
            "pose_format": "coco133",
            "prompt": PROMPT_EN,
            "gloss_prompt": PROMPT_GLOSS if use_gloss else None,
            "multi_task_gloss": use_gloss,
            "init": "openasl_pose_only_slt",
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "modules_to_save": None,
            "pure_isl": True,
            "dev_all": final_sm["dev_all"],
            "test_overall": final_sm["test_overall"],
        },
    }, ckpt_out)
    print(f"[Saved] {ckpt_out.name} ({ckpt_out.stat().st_size / 1e6:.1f} MB)", flush=True)

    del model, seed_states
    gc.collect(); torch.cuda.empty_cache()

    # 3. Strict Session-Disjoint Generalization Run (skip if already trained in parallel on GPU 1!)
    if sess_run is None:
        _, sess_run = train_one("Session-Disjoint-42", 42, "split_session", MAIN_EPOCHS)

    # 4. Paired Bootstrap 95% CIs & two-sided p-values (1,000 resamples) vs Baselines & Key Ablations
    final_preds_clean = [{k: v for k, v in e.items() if k != "video_path"} for e in final_ex]
    sig_tests = {}
    for nm, binfo in part_a.get("baselines", {}).items():
        if "test_predictions" in binfo:
            sig_tests[f"final_vs_{nm}"] = paired_bootstrap(final_preds_clean, binfo["test_predictions"], sacrebleu, rouge_sc)
    for nm in ("A1_LoRA_Only", "A2_Pose_Only", "A3_No_Aug", "A4_No_Face", "A5_No_Anchor", "A6_Joint_NoGloss", "A7_Joint_MT_Gloss"):
        ainfo = part_a.get("ablations", {}).get(nm, {})
        if "test_predictions" in ainfo:
            sig_tests[f"final_vs_{nm}"] = paired_bootstrap(final_preds_clean, ainfo["test_predictions"], sacrebleu, rouge_sc)
    sig_tests["final_vs_seed42"] = paired_bootstrap(final_preds_clean, seed_runs[0]["test_predictions"], sacrebleu, rouge_sc)

    # 5. Export ALL verified unseen HD test clips (>=90% Word F1, >=1.5s) across ALL 3 corpora (ISLVT guaranteed first!)
    exp_dir = work / "verified_unseen_hd_v3"
    exp_dir.mkdir(parents=True, exist_ok=True)
    cands = [e for e in final_ex if e["word_f1"] >= 90.0 and e["dur"] >= 1.5]
    cands.sort(key=lambda e: (-(1 if e["source"] == "islvt" else 0), -(1 if max(e["w"], e["h"]) >= 960 else 0), -(1 if e["exact"] else 0), e["source"], e["clip_id"]))
    exported = []
    for e in cands[:180]:
        out_name = f"{e['clip_id']}.mp4"
        if export_h264_mp4(e["video_path"], exp_dir / out_name, max_dim=720):
            ds_lbl = {"biswajit": "ISL-HD Sentences (Unseen Data)", "csltr_hd": "ISL-CSLTR HD (Unseen Data)", "islvt": "ISLVT HD (Unseen Data)"}.get(e["source"], "ISL (Unseen Data)")
            exported.append({
                "id": e["clip_id"], "dataset": ds_lbl, "label": e["ref"], "name": out_name,
                "video": f"data/continuous_eval_clips/{out_name}", "gold_text": e["ref"], "gloss": e.get("gloss", ""),
                "sign_mode": "isl", "w": e["w"], "h": e["h"], "dur": e["dur"],
                "kaggle_f1": e["word_f1"], "kaggle_exact": e["exact"], "kaggle_pred": e["hyp"],
            })
    (exp_dir / "benchmarks.json").write_text(json.dumps(exported, indent=2), encoding="utf-8")
    print(f"[Export] Saved {len(exported)} unseen HD test clips ({dict(collections.Counter(x['dataset'] for x in exported))})", flush=True)

    # 6. Unified Master Report JSON (cleanly compatible with /api/stats + paper figure builder!)
    def _strip_preds(obj):
        if isinstance(obj, dict):
            return {k: _strip_preds(v) for k, v in obj.items() if k != "test_predictions"}
        return obj

    splits_compat = {}
    for sp_nm, sp_m in final_sm.items():
        if sp_nm == "dev_all":
            ex_list = []
        elif sp_nm == "test_overall":
            ex_list = final_preds_clean
        elif sp_nm == "test_sentences_only":
            ex_list = [e for e in final_preds_clean if e["is_multiword"]]
        else:
            src_k = sp_nm.replace("test_", "")
            ex_list = [e for e in final_preds_clean if e["source"] == src_k]
        splits_compat[sp_nm] = {"metrics": sp_m, "examples": ex_list}

    master = {
        "version": "journal_v3",
        "selected_variant": final_choice,
        "multi_task_gloss": use_gloss,
        "prompt": PROMPT_EN,
        "gloss_prompt": PROMPT_GLOSS if use_gloss else None,
        "dataset_audit": {k: v for k, v in ds_audit.items() if k != "islvt_excel_mapping"},
        "islvt_excel_rows_audited": len(ds_audit.get("islvt_excel_mapping", [])),
        "splits": splits_compat,
        "final_gloss_metrics": final_gm,
        "error_taxonomy": {
            "test_overall": error_taxonomy(final_preds_clean),
            "test_biswajit": error_taxonomy([e for e in final_preds_clean if e["source"] == "biswajit"]),
            "test_csltr_hd": error_taxonomy([e for e in final_preds_clean if e["source"] == "csltr_hd"]),
            "test_islvt": error_taxonomy([e for e in final_preds_clean if e["source"] == "islvt"]),
        },
        "soup_variants": {"model_soup_raw": sm_soup_raw, "model_soup_bn": sm_soup_bn},
        "multi_seed": {"seeds": SEEDS, "summary": seed_summary, "runs": [_strip_preds(r) for r in seed_runs]},
        "session_disjoint": sess_run,
        "baselines": _strip_preds(part_a.get("baselines", {})),
        "ablations": _strip_preds(part_a.get("ablations", {})),
        "part_a_winner": part_a.get("winner"),
        "significance_tests": sig_tests,
        "exported_verified_unseen_count": len(exported),
        "exported_by_dataset": dict(collections.Counter(x["dataset"] for x in exported)),
    }
    (work / "journal_v3_results.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print("[ALL DONE PART B] Saved journal_v3_results.json & unisign_pure_isl_v3_soup.pt!", flush=True)


if __name__ == "__main__":
    main()

"""Journal v3 Part A: Reviewer-Proof Baselines & Controlled Single-Variable Ablations.

Loads pre-extracted COCO-133 64-frame pose cache (coco133_hd_cache.npz) in <1s!
Runs on IDENTICAL zero-leakage split_main (strictly Excel-grounded ISLVT + CSLTR-HD + biswajit002):
  Baselines:
    - B0_MostFreq         : Majority training sentence per dataset / overall
    - B1_Pose1NN          : 1-NN cosine retrieval over pooled normalized COCO-133 embeddings
    - B2_BiGRU_Seq2Seq    : From-scratch 2-layer BiGRU + Attention word-level Seq2Seq (no pretraining)
    - B3_UniSign_ZeroShot : ZechengLi19/Uni-Sign openasl_pose_only_slt.pth zero-shot (no ISL fine-tuning)
  Controlled Ablations (identical seed=42, epochs=16, optimizer, dev selection, Beam=4 eval):
    - A1_LoRA_Only        : Frozen ST-GCN + trainable mT5-base LoRA
    - A2_Pose_Only        : Trainable ST-GCN + frozen mT5-base (no LoRA)
    - A3_No_Aug           : Joint ST-GCN + LoRA, NO pose augmentations
    - A4_No_Face          : Joint ST-GCN + LoRA, zeroed face_all stream (manual-only ablation)
    - A5_No_Anchor        : Joint ST-GCN + LoRA, NO body-anchor residual on hands/face
    - A6_Joint_NoGloss    : Full Joint ST-GCN + LoRA, English-only prompt
    - A7_Joint_MT_Gloss   : Full Joint ST-GCN + LoRA, Multi-Task Gold ISL Gloss + English Dual-Prompt!

Incremental JSON checkpoint saved after every experiment to /kaggle/working/v3_ablations_results.json.
"""

import collections
import gc
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

SEED = 42
ABL_EPOCHS = 16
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


def seed_all(seed: int = 42) -> None:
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


def coco133_to_unisign_parts(
    kps_in: np.ndarray,
    scs_in: np.ndarray,
    max_length: int = MAX_POSE_LEN,
    is_train: bool = False,
    zero_face: bool = False,
) -> Dict[str, torch.Tensor]:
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
                kps_arr = kps_arr[c0:t_len - c1]
                scs_arr = scs_arr[c0:t_len - c1]
                t_len = len(kps_arr)
        factor = float(np.random.uniform(0.78, 1.25))
        new_t = max(8, min(max_length, int(round(t_len * factor))))
        if new_t != t_len:
            idx = np.linspace(0, t_len - 1, new_t).round().astype(int)
            kps_arr = kps_arr[idx]
            scs_arr = scs_arr[idx]
            t_len = new_t
        ar = float(np.random.uniform(0.86, 1.16))
        kps_arr[..., 0] *= ar
        if float(np.random.rand()) < 0.5:
            ang = math.radians(float(np.random.uniform(-6.0, 6.0)))
            ca, sa = math.cos(ang), math.sin(ang)
            cx = float(kps_arr[..., 0].mean())
            cy = float(kps_arr[..., 1].mean())
            dx, dy = kps_arr[..., 0] - cx, kps_arr[..., 1] - cy
            kps_arr[..., 0] = cx + dx * ca - dy * sa
            kps_arr[..., 1] = cy + dx * sa + dy * ca
        if float(np.random.rand()) < 0.7:
            kps_arr += np.random.normal(0.0, 0.85, size=kps_arr.shape).astype(np.float32)
        if float(np.random.rand()) < 0.4:
            drop_mask = np.random.rand(t_len) < 0.08
            scs_arr[drop_mask] = 0.0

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
    if zero_face:
        out["face_all"] = torch.zeros((len(kps_arr), 18, 3), dtype=torch.float32)
    else:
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


def word_f1(pred: str, gold: str) -> Tuple[float, bool]:
    clean = lambda s: re.findall(r"[a-z0-9]+", (s or "").lower())
    p_toks, g_toks = clean(pred), clean(gold)
    if not p_toks or not g_toks:
        return 0.0, False
    if p_toks == g_toks:
        return 100.0, True
    p_c, g_c = collections.Counter(p_toks), collections.Counter(g_toks)
    ov = sum((p_c & g_c).values())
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
        f1s.append(fv)
        ems.append(1.0 if ev else 0.0)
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


def load_cache() -> Tuple[List[Dict[str, Any]], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    inp = Path("/kaggle/input")
    npz_hits = list(inp.rglob("coco133_hd_cache.npz"))
    meta_hits = list(inp.rglob("cache_metadata.json"))
    assert npz_hits and meta_hits, f"Pose cache not found under /kaggle/input! Contents: {list(inp.iterdir())}"
    t0 = time.time()
    meta = json.loads(meta_hits[0].read_text(encoding="utf-8"))
    z = np.load(npz_hits[0])
    kps_all, scs_all, offsets = z["kps"], z["scs"], z["offsets"]
    pose_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for i, rec in enumerate(meta):
        a, b = int(offsets[i]), int(offsets[i + 1])
        pose_map[rec["clip_id"]] = (kps_all[a:b], scs_all[a:b])
    print(f"[Cache] Loaded {len(meta)} clips ({len(kps_all)} frames) in {time.time() - t0:.2f}s!", flush=True)
    return meta, pose_map


def pooled_pose_vec(kps: np.ndarray, scs: np.ndarray) -> np.ndarray:
    parts = coco133_to_unisign_parts(kps, scs, max_length=64, is_train=False)
    xs = [parts[m].numpy().reshape(parts["body"].shape[0], -1) for m in ("body", "left", "right", "face_all")]
    seq = np.concatenate(xs, axis=-1)  # (T, 207)
    feat = np.concatenate([seq.mean(axis=0), seq.std(axis=0)], axis=0).astype(np.float32)
    return feat / (np.linalg.norm(feat) + 1e-8)


class BiGRUSeq2Seq(nn.Module):
    """From-scratch non-pretrained baseline: 2-layer BiGRU encoder + scaled dot-product attention GRU decoder."""
    def __init__(self, in_dim: int, vocab_size: int, hid: int = 256, emb_dim: int = 128):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(0.2))
        self.enc = nn.GRU(hid, hid // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.dec_cell = nn.GRUCell(emb_dim + hid, hid)
        self.out = nn.Linear(hid * 2, vocab_size)

    def _attn(self, h: torch.Tensor, enc_out: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        sc = torch.bmm(enc_out, h.unsqueeze(-1)).squeeze(-1) / math.sqrt(enc_out.size(-1))
        sc = sc.masked_fill(mask == 0, -1e9)
        w = torch.softmax(sc, dim=-1)
        return torch.bmm(w.unsqueeze(1), enc_out).squeeze(1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, tgt_ids: torch.Tensor, tf_prob: float = 0.7) -> torch.Tensor:
        enc_out, _ = self.enc(self.in_proj(x))
        h = (enc_out * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        logits = []
        inp_tok = tgt_ids[:, 0]
        for t in range(1, tgt_ids.size(1)):
            ctx = self._attn(h, enc_out, mask)
            h = self.dec_cell(torch.cat([self.emb(inp_tok), ctx], dim=-1), h)
            lg = self.out(torch.cat([h, ctx], dim=-1))
            logits.append(lg)
            inp_tok = tgt_ids[:, t] if random.random() < tf_prob else lg.argmax(dim=-1)
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def greedy_decode(self, x: torch.Tensor, mask: torch.Tensor, bos: int, eos: int, max_len: int = 24) -> List[List[int]]:
        enc_out, _ = self.enc(self.in_proj(x))
        h = (enc_out * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1)
        bs = x.size(0)
        inp_tok = torch.full((bs,), bos, dtype=torch.long, device=x.device)
        preds = [[] for _ in range(bs)]
        done = [False] * bs
        for _ in range(max_len):
            ctx = self._attn(h, enc_out, mask)
            h = self.dec_cell(torch.cat([self.emb(inp_tok), ctx], dim=-1), h)
            nxt = self.out(torch.cat([h, ctx], dim=-1)).argmax(dim=-1)
            for i in range(bs):
                ti = int(nxt[i].item())
                if not done[i]:
                    if ti == eos:
                        done[i] = True
                    else:
                        preds[i].append(ti)
            if all(done):
                break
            inp_tok = nxt
        return preds


def run_simple_baselines(meta, pose_map, device, sacrebleu_mod, rouge_sc) -> Dict[str, Any]:
    tr = [r for r in meta if r["split_main"] == "train"]
    te = [r for r in meta if r["split_main"].startswith("test_")]
    te_bis = [r for r in te if r["source"] == "biswajit"]
    te_csl = [r for r in te if r["source"] == "csltr_hd"]
    te_isl = [r for r in te if r["source"] == "islvt"]
    te_mw = [r for r in te if r.get("is_multiword", True)]

    def eval_pred_map(pred_map: Dict[str, str]) -> Dict[str, Any]:
        out = {}
        for nm, sub in [("test_overall", te), ("test_sentences_only", te_mw), ("test_biswajit", te_bis), ("test_csltr_hd", te_csl), ("test_islvt", te_isl)]:
            out[nm] = compute_metrics([pred_map[r["clip_id"]] for r in sub], [r["text"] for r in sub], nm, sacrebleu_mod, rouge_sc)
        out["test_predictions"] = [
            {"clip_id": r["clip_id"], "source": r["source"], "is_multiword": r.get("is_multiword", True), "ref": r["text"], "hyp": pred_map[r["clip_id"]], "word_f1": word_f1(pred_map[r["clip_id"]], r["text"])[0], "exact": word_f1(pred_map[r["clip_id"]], r["text"])[1]}
            for r in te
        ]
        return out

    # B0: Most-Frequent Sentence (global majority)
    maj_global = collections.Counter(r["text"] for r in tr).most_common(1)[0][0]
    b0 = eval_pred_map({r["clip_id"]: maj_global for r in te})
    print(f"[B0_MostFreq] overall={b0['test_overall']} (pred={maj_global!r})", flush=True)

    # B1: Pose 1-NN Cosine Retrieval (COCO-133 temporal mean+std)
    tr_vecs = np.stack([pooled_pose_vec(*pose_map[r["clip_id"]]) for r in tr], axis=0)
    tr_txts = [r["text"] for r in tr]
    pm1 = {}
    for r in te:
        v = pooled_pose_vec(*pose_map[r["clip_id"]])
        idx = int(np.argmax(tr_vecs @ v))
        pm1[r["clip_id"]] = tr_txts[idx]
    b1 = eval_pred_map(pm1)
    print(f"[B1_Pose1NN] overall={b1['test_overall']}", flush=True)

    # B2: From-Scratch BiGRU + Attention Seq2Seq (40 epochs, word-level vocab)
    seed_all(SEED)
    tok_fn = lambda s: re.findall(r"[a-z0-9']+", s.lower())
    word_cnt = collections.Counter(w for r in tr for w in tok_fn(r["text"]))
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + [w for w, c in word_cnt.most_common()]
    stoi = {w: i for i, w in enumerate(vocab)}

    def enc_seq(rec):
        parts = coco133_to_unisign_parts(*pose_map[rec["clip_id"]], max_length=64, is_train=False)
        return np.concatenate([parts[m].numpy().reshape(parts["body"].shape[0], -1) for m in ("body", "left", "right", "face_all")], axis=-1)

    tr_x = [enc_seq(r) for r in tr]
    tr_y = [[1] + [stoi.get(w, 3) for w in tok_fn(r["text"])] + [2] for r in tr]
    te_x = [enc_seq(r) for r in te]

    def pad_batch(xs, ys=None):
        mt = max(len(a) for a in xs)
        bx = np.zeros((len(xs), mt, xs[0].shape[1]), dtype=np.float32)
        bm = np.zeros((len(xs), mt), dtype=np.float32)
        for i, a in enumerate(xs):
            bx[i, :len(a)] = a
            bm[i, :len(a)] = 1.0
        tx = torch.from_numpy(bx).to(device)
        tm = torch.from_numpy(bm).to(device)
        if ys is None:
            return tx, tm
        ml = max(len(y) for y in ys)
        by = np.zeros((len(ys), ml), dtype=np.int64)
        for i, y in enumerate(ys):
            by[i, :len(y)] = y
        return tx, tm, torch.from_numpy(by).to(device)

    gru = BiGRUSeq2Seq(207, len(vocab), hid=256, emb_dim=128).to(device)
    opt = torch.optim.AdamW(gru.parameters(), lr=2.5e-3, weight_decay=1e-2)
    idxs = list(range(len(tr_x)))
    for ep in range(1, 41):
        gru.train()
        random.shuffle(idxs)
        for b0_i in range(0, len(idxs), 32):
            bi = idxs[b0_i:b0_i + 32]
            tx, tm, ty = pad_batch([tr_x[i] for i in bi], [tr_y[i] for i in bi])
            lg = gru(tx, tm, ty, tf_prob=0.65)
            loss = F.cross_entropy(lg.reshape(-1, len(vocab)), ty[:, 1:].reshape(-1), ignore_index=0)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(gru.parameters(), 1.0); opt.step()
    gru.eval()
    pm2 = {}
    for b0_i in range(0, len(te_x), 32):
        tx, tm = pad_batch(te_x[b0_i:b0_i + 32])
        pids = gru.greedy_decode(tx, tm, 1, 2, max_len=24)
        for j, seq in enumerate(pids):
            txt_p = " ".join(vocab[t] for t in seq if t >= 4)
            pm2[te[b0_i + j]["clip_id"]] = (txt_p[:1].upper() + txt_p[1:]) if txt_p else ""
    b2 = eval_pred_map(pm2)
    print(f"[B2_BiGRU_Seq2Seq] overall={b2['test_overall']}", flush=True)
    del gru, opt; gc.collect(); torch.cuda.empty_cache()
    return {"B0_MostFreq": b0, "B1_Pose1NN": b1, "B2_BiGRU_Seq2Seq": b2}


def build_model_class(MT5Config, MT5ForConditionalGeneration, T5Tokenizer, LoraConfig, TaskType, get_peft_model, Graph, get_stgcn_chain):
    class UniSignV3(nn.Module):
        def __init__(self, pretrained_path: str, use_lora: bool = True, train_pose: bool = True, use_anchor: bool = True, use_grad_ckpt: bool = False):
            super().__init__()
            self.modes = ["body", "left", "right", "face_all"]
            self.use_anchor = use_anchor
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

            for p in self.mt5_model.parameters():
                p.requires_grad = False
            if use_lora:
                lora_cfg = LoraConfig(
                    task_type=TaskType.SEQ_2_SEQ_LM,
                    r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.10,
                    target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
                )
                self.mt5_model = get_peft_model(self.mt5_model, lora_cfg)
                if use_grad_ckpt:
                    try:
                        self.mt5_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    except TypeError:
                        self.mt5_model.gradient_checkpointing_enable()
                    self.mt5_model.enable_input_require_grads()

            pose_prefixes = ("proj_linear.", "gcn_modules.", "fusion_gcn_modules.", "part_para", "pose_proj.")
            for n, p in self.named_parameters():
                if n.startswith(pose_prefixes):
                    p.requires_grad = train_pose

        def encode_pose_embeds(self, src_input: Dict[str, Any]) -> torch.Tensor:
            feats = []
            body_feat = None
            for part in self.modes:
                x = self.proj_linear[part](src_input[part].float()).permute(0, 3, 1, 2)
                g = self.gcn_modules[part](x)
                if part == "body":
                    body_feat = g
                elif self.use_anchor:
                    if part == "left":
                        g = g + body_feat[..., -2][..., None].detach()
                    elif part == "right":
                        g = g + body_feat[..., -1][..., None].detach()
                    else:
                        g = g + body_feat[..., 0][..., None].detach()
                g = self.fusion_gcn_modules[part](g)
                feats.append(g.mean(-1).transpose(1, 2))
            return self.pose_proj(torch.cat(feats, dim=-1) + self.part_para)

        def build_prompted_inputs(self, embeds: torch.Tensor, pose_mask: torch.Tensor, prompt_str: str):
            bs = embeds.size(0)
            tok = self.mt5_tokenizer([prompt_str] * bs, padding="longest", truncation=True, return_tensors="pt").to(embeds.device)
            p_emb = self.mt5_model.get_encoder().embed_tokens(tok["input_ids"])
            inputs_embeds = torch.cat([p_emb, embeds.to(dtype=p_emb.dtype)], dim=1)
            attn = torch.cat([tok["attention_mask"], pose_mask.to(embeds.device)], dim=1)
            return inputs_embeds, attn

        def compute_seq_loss(self, embeds: torch.Tensor, pose_mask: torch.Tensor, texts: List[str], prompt_str: str, label_smoothing: float = 0.08) -> torch.Tensor:
            ie, attn = self.build_prompted_inputs(embeds, pose_mask, prompt_str)
            tgt = self.mt5_tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
            labels = tgt["input_ids"].to(ie.device)
            labels[labels == self.mt5_tokenizer.pad_token_id] = -100
            out = self.mt5_model(inputs_embeds=ie, attention_mask=attn, labels=labels, return_dict=True)
            loss_fct = nn.CrossEntropyLoss(label_smoothing=label_smoothing, ignore_index=-100)
            return loss_fct(out["logits"].view(-1, out["logits"].size(-1)).float(), labels.view(-1))

        @torch.no_grad()
        def generate_text(self, src_input: Dict[str, Any], prompt_str: str = PROMPT_EN, max_new_tokens: int = 48, num_beams: int = 4) -> List[str]:
            embeds = self.encode_pose_embeds(src_input)
            ie, attn = self.build_prompted_inputs(embeds, src_input["attention_mask"], prompt_str)
            seqs = self.mt5_model.generate(
                inputs_embeds=ie, attention_mask=attn,
                max_new_tokens=max_new_tokens, num_beams=num_beams,
                early_stopping=True, no_repeat_ngram_size=3,
            )
            return [t.strip() for t in self.mt5_tokenizer.batch_decode(seqs, skip_special_tokens=True)]

    return UniSignV3


def make_dataset_cls(pose_map):
    class CacheISLDataset(Dataset):
        def __init__(self, rows: List[Dict[str, Any]], is_train: bool = False, zero_face: bool = False):
            self.rows = rows
            self.is_train = is_train
            self.zero_face = zero_face

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int):
            r = self.rows[idx]
            kps, scs = pose_map[r["clip_id"]]
            parts = coco133_to_unisign_parts(kps, scs, max_length=MAX_POSE_LEN, is_train=self.is_train, zero_face=self.zero_face)
            return r, parts

    def collate_fn(batch):
        max_t = max(b[1]["body"].shape[0] for b in batch)
        bs = len(batch)
        modes = ("body", "left", "right", "face_all")
        out_src = {m: torch.zeros((bs, max_t, batch[0][1][m].shape[1], 3), dtype=torch.float32) for m in modes}
        mask = torch.zeros((bs, max_t), dtype=torch.long)
        for i, (r, parts) in enumerate(batch):
            tl = parts["body"].shape[0]
            for m in modes:
                out_src[m][i, :tl] = parts[m]
            mask[i, :tl] = 1
        out_src["attention_mask"] = mask
        return out_src, [b[0] for b in batch]

    return CacheISLDataset, collate_fn


def run_unisign_exp(
    name: str,
    cfg: Dict[str, Any],
    meta: List[Dict[str, Any]],
    pose_map,
    UniSignV3,
    openasl_ckpt: str,
    device: torch.device,
    sacrebleu_mod,
    rouge_sc,
    use_grad_ckpt: bool = False,
) -> Dict[str, Any]:
    seed_all(SEED)
    t_exp = time.time()
    CacheDS, collate_fn = make_dataset_cls(pose_map)
    train_rows = [r for r in meta if r["split_main"] == "train"]
    dev_rows = [r for r in meta if r["split_main"].startswith("dev_")]
    test_rows = [r for r in meta if r["split_main"].startswith("test_")]

    model = UniSignV3(
        openasl_ckpt,
        use_lora=cfg["use_lora"],
        train_pose=cfg["train_pose"],
        use_anchor=cfg["use_anchor"],
        use_grad_ckpt=use_grad_ckpt,
    ).to(device)

    @torch.no_grad()
    def eval_split(rows, split_name: str, prompt_str: str = PROMPT_EN, target_key: str = "text", num_beams: int = 4):
        if not rows:
            return {"split": split_name, "count": 0}, []
        model.eval()
        dl = DataLoader(CacheDS(rows, is_train=False, zero_face=cfg["zero_face"]), batch_size=8, shuffle=False, collate_fn=collate_fn)
        hyps, refs, recs = [], [], []
        for src, rlist in dl:
            for k in ("body", "left", "right", "face_all", "attention_mask"):
                src[k] = src[k].to(device)
            hyps.extend(model.generate_text(src, prompt_str=prompt_str, num_beams=num_beams))
            refs.extend([r[target_key] for r in rlist])
            recs.extend(rlist)
        m = compute_metrics(hyps, refs, split_name, sacrebleu_mod, rouge_sc)
        ex = [{"clip_id": r["clip_id"], "source": r["source"], "is_multiword": r.get("is_multiword", True), "ref": rf, "hyp": hp, "word_f1": word_f1(hp, rf)[0], "exact": word_f1(hp, rf)[1]} for r, rf, hp in zip(recs, refs, hyps)]
        return m, ex

    history = []
    if cfg["epochs"] > 0:
        src_counts = collections.Counter(r["source"] for r in train_rows)
        target_mix = {"biswajit": 0.30, "csltr_hd": 0.42, "islvt": 0.28}
        sw = [target_mix.get(r["source"], 0.25) / max(1, src_counts.get(r["source"], 1)) for r in train_rows]
        sampler = WeightedRandomSampler(sw, num_samples=len(train_rows), replacement=True)
        train_loader = DataLoader(CacheDS(train_rows, is_train=cfg["use_aug"], zero_face=cfg["zero_face"]), batch_size=BATCH_SIZE, sampler=sampler, collate_fn=collate_fn)

        pose_prefixes = ("proj_linear.", "gcn_modules.", "fusion_gcn_modules.", "part_para", "pose_proj.")
        pose_p, lora_p = [], []
        for n, p in model.named_parameters():
            if p.requires_grad:
                (pose_p if n.startswith(pose_prefixes) else lora_p).append(p)
        pgs = []
        if pose_p:
            pgs.append({"params": pose_p, "lr": LR_POSE})
        if lora_p:
            pgs.append({"params": lora_p, "lr": LR_LORA})
        opt = torch.optim.AdamW(pgs, weight_decay=0.02)
        steps_ep = max(1, math.ceil(len(train_loader) / GRAD_ACCUM))
        tot_steps = cfg["epochs"] * steps_ep
        warmup = max(8, int(0.08 * tot_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda=lambda s: (s / warmup) if s < warmup else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, tot_steps - warmup))))
        )

        best_comb = -1.0
        best_state = None
        best_ep = 0
        for ep in range(1, cfg["epochs"] + 1):
            t0 = time.time()
            model.train()
            if not cfg["train_pose"]:
                # Keep frozen ST-GCN BatchNorm running stats completely immutable during LoRA-only ablation
                for mod_name in ("gcn_modules", "fusion_gcn_modules"):
                    getattr(model, mod_name).eval()
            opt.zero_grad(set_to_none=True)
            tot_l, tot_gl, nb = 0.0, 0.0, 0
            for step, (src, rlist) in enumerate(train_loader, 1):
                for k in ("body", "left", "right", "face_all", "attention_mask"):
                    src[k] = src[k].to(device)
                embeds = model.encode_pose_embeds(src)
                loss = model.compute_seq_loss(embeds, src["attention_mask"], [r["text"] for r in rlist], PROMPT_EN, label_smoothing=0.08)
                gl_val = 0.0
                if cfg["use_gloss"]:
                    gl_idx = [i for i, r in enumerate(rlist) if r.get("has_gold_gloss") and r.get("gloss")]
                    if gl_idx:
                        idx_t = torch.tensor(gl_idx, dtype=torch.long, device=device)
                        l_gl = model.compute_seq_loss(
                            embeds.index_select(0, idx_t),
                            src["attention_mask"].index_select(0, idx_t),
                            [rlist[i]["gloss"] for i in gl_idx],
                            PROMPT_GLOSS,
                            label_smoothing=0.05,
                        )
                        gl_val = float(l_gl.item())
                        loss = loss + LAMBDA_GLOSS * l_gl
                (loss / GRAD_ACCUM).backward()
                tot_l += float(loss.item())
                tot_gl += gl_val
                nb += 1
                if step % GRAD_ACCUM == 0 or step == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            avg_l = tot_l / max(1, nb)
            if ep in (4, 8, 12, cfg["epochs"]):
                m_dev, _ = eval_split(dev_rows, "dev_all", num_beams=1)
                comb = 0.45 * m_dev["word_f1"] + 0.35 * m_dev["rouge_l"] + 0.20 * m_dev["exact_match"]
                print(f"  [{name} ep {ep:02d}/{cfg['epochs']}] loss={avg_l:.4f} gl={tot_gl/max(1,nb):.3f} | DEV F1={m_dev['word_f1']} RL={m_dev['rouge_l']} B4={m_dev['bleu_4']} EM={m_dev['exact_match']}% ({time.time()-t0:.1f}s)", flush=True)
                history.append({"epoch": ep, "loss": round(avg_l, 4), "dev_all": m_dev})
                if comb > best_comb:
                    best_comb = comb
                    best_ep = ep
                    sd = model.state_dict()
                    best_state = {k: v.detach().cpu().clone() for k, v in sd.items() if k.startswith(pose_prefixes) or "lora_" in k}
            else:
                print(f"  [{name} ep {ep:02d}/{cfg['epochs']}] loss={avg_l:.4f} ({time.time()-t0:.1f}s)", flush=True)

        if best_state is not None:
            model.load_state_dict(best_state, strict=False)
            del best_state
        best_meta_ep = best_ep
    else:
        best_meta_ep = 0

    # Final Beam=4 evaluation across ALL splits
    m_all, ex_all = eval_split(test_rows, "test_overall", num_beams=4)
    sub_metrics = {"test_overall": m_all}
    for nm, pred_fn in [
        ("test_sentences_only", lambda e: e["is_multiword"]),
        ("test_biswajit", lambda e: e["source"] == "biswajit"),
        ("test_csltr_hd", lambda e: e["source"] == "csltr_hd"),
        ("test_islvt", lambda e: e["source"] == "islvt"),
    ]:
        sel = [e for e in ex_all if pred_fn(e)]
        sub_metrics[nm] = compute_metrics([e["hyp"] for e in sel], [e["ref"] for e in sel], nm, sacrebleu_mod, rouge_sc)
    m_dev_b4, _ = eval_split(dev_rows, "dev_all", num_beams=4)
    sub_metrics["dev_all"] = m_dev_b4

    gloss_metrics = None
    if cfg["use_gloss"]:
        gl_test = [r for r in test_rows if r.get("has_gold_gloss") and r.get("gloss")]
        gloss_metrics, _ = eval_split(gl_test, "test_gloss_all", prompt_str=PROMPT_GLOSS, target_key="gloss", num_beams=4)
        print(f"  [{name} GLOSS] n={gloss_metrics['count']} B4={gloss_metrics['bleu_4']} RL={gloss_metrics['rouge_l']} F1={gloss_metrics['word_f1']}", flush=True)

    dt = round(time.time() - t_exp, 1)
    print(
        f"[DONE {name}] best_ep={best_meta_ep} | ALL: EM={m_all['exact_match']}% F1={m_all['word_f1']} B4={m_all['bleu_4']} RL={m_all['rouge_l']} chrF={m_all['chrf']} | "
        f"BIS={sub_metrics['test_biswajit']['exact_match']}% CSL={sub_metrics['test_csltr_hd']['exact_match']}% ISLVT={sub_metrics['test_islvt']['exact_match']}% ({dt}s)",
        flush=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "name": name,
        "config": cfg,
        "best_epoch": best_meta_ep,
        "elapsed_s": dt,
        "metrics": sub_metrics,
        "gloss_metrics": gloss_metrics,
        "history": history,
        "test_predictions": ex_all,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    setup_env()
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, TaskType, get_peft_model
    from stgcn_layers import Graph, get_stgcn_chain
    from transformers import MT5Config, MT5ForConditionalGeneration, T5Tokenizer
    import sacrebleu
    from rouge_score import rouge_scorer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Env] Torch={torch.__version__} Device={device} bf16={torch.cuda.is_available() and torch.cuda.is_bf16_supported()}", flush=True)
    meta, pose_map = load_cache()
    rouge_sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    openasl_ckpt = hf_hub_download("ZechengLi19/Uni-Sign", "openasl_pose_only_slt.pth")
    UniSignV3 = build_model_class(MT5Config, MT5ForConditionalGeneration, T5Tokenizer, LoraConfig, TaskType, get_peft_model, Graph, get_stgcn_chain)

    out_path = Path("/kaggle/working/v3_ablations_results.json")
    results: Dict[str, Any] = {"baselines": {}, "ablations": {}, "meta": {"epochs": ABL_EPOCHS, "seed": SEED}}

    def save_now() -> None:
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 1. Fast baselines (B0, B1, B2)
    results["baselines"].update(run_simple_baselines(meta, pose_map, device, sacrebleu, rouge_sc))
    save_now()

    # Probe worst-case A7 dual-pass (EN + Gloss at bs=8, T=64) without gradient checkpointing
    use_grad_ckpt = False
    try:
        m_probe = UniSignV3(openasl_ckpt, use_lora=True, train_pose=True, use_anchor=True, use_grad_ckpt=False).to(device)
        dummy_src = {
            "body": torch.randn((BATCH_SIZE, 64, 9, 3), device=device),
            "left": torch.randn((BATCH_SIZE, 64, 21, 3), device=device),
            "right": torch.randn((BATCH_SIZE, 64, 21, 3), device=device),
            "face_all": torch.randn((BATCH_SIZE, 64, 18, 3), device=device),
            "attention_mask": torch.ones((BATCH_SIZE, 64), dtype=torch.long, device=device),
        }
        emb = m_probe.encode_pose_embeds(dummy_src)
        l1 = m_probe.compute_seq_loss(emb, dummy_src["attention_mask"], ["Hello how are you doing today"] * BATCH_SIZE, PROMPT_EN)
        l2 = m_probe.compute_seq_loss(emb, dummy_src["attention_mask"], ["HELLO HOW YOU TODAY"] * BATCH_SIZE, PROMPT_GLOSS)
        (l1 + LAMBDA_GLOSS * l2).backward()
        del m_probe, dummy_src, emb, l1, l2
        torch.cuda.empty_cache()
        print("[VRAM Probe] Worst-case bs=8 dual-pass fits WITHOUT gradient checkpointing (fast mode enabled!)", flush=True)
    except RuntimeError as e:
        use_grad_ckpt = True
        torch.cuda.empty_cache()
        print(f"[VRAM Probe] Falling back to gradient checkpointing: {str(e)[:100]}", flush=True)
    results["meta"]["use_grad_ckpt"] = use_grad_ckpt

    # 2. B3 Zero-Shot OpenASL
    results["baselines"]["B3_UniSign_ZeroShot"] = run_unisign_exp(
        "B3_UniSign_ZeroShot",
        {"epochs": 0, "use_lora": False, "train_pose": False, "use_aug": False, "zero_face": False, "use_anchor": True, "use_gloss": False},
        meta, pose_map, UniSignV3, openasl_ckpt, device, sacrebleu, rouge_sc, use_grad_ckpt=use_grad_ckpt,
    )
    save_now()

    # 3. Controlled Single-Variable Ablations (same seed=42, epochs=16)
    ablation_specs = [
        ("A1_LoRA_Only",      {"epochs": ABL_EPOCHS, "use_lora": True,  "train_pose": False, "use_aug": True,  "zero_face": False, "use_anchor": True,  "use_gloss": False}),
        ("A2_Pose_Only",      {"epochs": ABL_EPOCHS, "use_lora": False, "train_pose": True,  "use_aug": True,  "zero_face": False, "use_anchor": True,  "use_gloss": False}),
        ("A3_No_Aug",         {"epochs": ABL_EPOCHS, "use_lora": True,  "train_pose": True,  "use_aug": False, "zero_face": False, "use_anchor": True,  "use_gloss": False}),
        ("A4_No_Face",        {"epochs": ABL_EPOCHS, "use_lora": True,  "train_pose": True,  "use_aug": True,  "zero_face": True,  "use_anchor": True,  "use_gloss": False}),
        ("A5_No_Anchor",      {"epochs": ABL_EPOCHS, "use_lora": True,  "train_pose": True,  "use_aug": True,  "zero_face": False, "use_anchor": False, "use_gloss": False}),
        ("A6_Joint_NoGloss",  {"epochs": ABL_EPOCHS, "use_lora": True,  "train_pose": True,  "use_aug": True,  "zero_face": False, "use_anchor": True,  "use_gloss": False}),
        ("A7_Joint_MT_Gloss", {"epochs": ABL_EPOCHS, "use_lora": True,  "train_pose": True,  "use_aug": True,  "zero_face": False, "use_anchor": True,  "use_gloss": True}),
    ]
    for nm, cfg in ablation_specs:
        results["ablations"][nm] = run_unisign_exp(
            nm, cfg, meta, pose_map, UniSignV3, openasl_ckpt, device, sacrebleu, rouge_sc, use_grad_ckpt=use_grad_ckpt
        )
        save_now()

    # Select architecture winner strictly on DEV_ALL (zero test leakage!)
    a6 = results["ablations"]["A6_Joint_NoGloss"]["metrics"]["dev_all"]
    a7 = results["ablations"]["A7_Joint_MT_Gloss"]["metrics"]["dev_all"]
    s6 = 0.4 * a6["bleu_4"] + 0.3 * a6["rouge_l"] + 0.3 * a6["word_f1"]
    s7 = 0.4 * a7["bleu_4"] + 0.3 * a7["rouge_l"] + 0.3 * a7["word_f1"]
    results["winner"] = "A7_Joint_MT_Gloss" if s7 >= s6 else "A6_Joint_NoGloss"
    results["winner_use_gloss"] = (s7 >= s6)
    results["winner_selection_split"] = "dev_all"
    save_now()
    print(f"[ALL DONE PART A] Dev-Selected Winner={results['winner']} (dev A6={s6:.2f} vs A7={s7:.2f})", flush=True)


if __name__ == "__main__":
    main()

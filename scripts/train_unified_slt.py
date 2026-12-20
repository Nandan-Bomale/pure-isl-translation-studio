import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.data.isl_text import ConceptVocab, clean_sentence_text, sentence_to_isl_concepts
from src.eval.metrics import compute_metrics
from src.models.lora_utils import apply_lora_to_decoder
from src.models.sign_conformer import SignConformerEncoder
from src.models.unified_slt import UnifiedSignSLT
from src.train.schedulers import get_cosine_schedule_with_warmup
from src.train.train_classifier import augment_skeleton_sequence, interpolate_dropped_hands
from src.utils import get_device, set_seed


def compute_wer(hypotheses: List[str], references: List[str]) -> float:
    """Compute Word Error Rate (%) cleanly using Levenshtein edit distance over lowercased words."""
    tot_edits = 0
    tot_words = 0
    for h, r in zip(hypotheses, references):
        hw = re.findall(r"[a-z0-9]+", h.lower())
        rw = re.findall(r"[a-z0-9]+", r.lower())
        n, m = len(rw), len(hw)
        if n == 0:
            tot_edits += m
            continue
        dp = list(range(m + 1))
        for i in range(1, n + 1):
            prev = dp[0]
            dp[0] = i
            for j in range(1, m + 1):
                cur = dp[j]
                cost = 0 if rw[i - 1] == hw[j - 1] else 1
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
                prev = cur
        tot_edits += dp[m]
        tot_words += n
    return round(100.0 * tot_edits / max(1, tot_words), 2)


class UnifiedSentenceDataset(Dataset):
    """Dataset serving real continuous ISL sentences + lexical vocabulary clips with CTC concept IDs."""

    def __init__(
        self,
        df: pd.DataFrame,
        vocab: ConceptVocab,
        cache_dir: str = "cache_v3/K",
        max_frames: int = 160,
        augment: bool = False,
    ):
        self.vocab = vocab
        self.augment = augment
        self.samples: List[Dict[str, Any]] = []
        cache_p = Path(cache_dir)
        for _, r in df.iterrows():
            cid = str(r["clip_id"])
            fp = cache_p / f"{cid}.npy"
            if not fp.exists():
                continue
            arr = np.load(fp).astype(np.float32)
            if len(arr) > max_frames:
                idx = np.linspace(0, len(arr) - 1, max_frames).astype(int)
                arr = arr[idx]
                arr[1:, 270:540] = arr[1:, :270] - arr[:-1, :270]
                arr[0, 270:540] = 0.0
            if arr.shape[-1] != 542 or len(arr) < 6:
                continue
            arr = interpolate_dropped_hands(arr)
            txt = clean_sentence_text(str(r["text"]))
            concepts = str(r.get("concepts", "")).split() or sentence_to_isl_concepts(txt)
            ctc_ids = vocab.encode_concepts(concepts)
            if not ctc_ids:
                continue
            src = str(r.get("source", ""))
            is_sent = src.startswith("isl_csltr") or src.startswith("islrtc_yt")
            self.samples.append({
                "clip_id": cid,
                "k": arr,
                "text": txt,
                "concepts": concepts,
                "ctc_ids": ctc_ids,
                "weight": 2.2 if is_sent else 1.0,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        it = self.samples[idx]
        k = it["k"]
        if self.augment:
            k = augment_skeleton_sequence(k, do_mirror=None, drop_hand=None, allow_time_stretch=True)
            if np.random.rand() < 0.50:
                # Bridge CSLTR (zero face) and ISLRTC/Data.gov/Webcam (non-zero face)
                k[:, 153:270] = 0.0
                k[:, 423:540] = 0.0
            # Global small torso/camera framing shift jitter (breaks static dataset centering shortcuts)
            dx, dy = float(np.random.uniform(-0.05, 0.05)), float(np.random.uniform(-0.05, 0.05))
            c = k[:, :270].reshape(len(k), 90, 3)
            nz = np.abs(c).sum(axis=-1) > 1e-6
            c[:, :, 0] = np.where(nz, c[:, :, 0] + dx, 0.0)
            c[:, :, 1] = np.where(nz, c[:, :, 1] + dy, 0.0)
            k[:, :270] = c.reshape(len(k), 270)
        return {
            "clip_id": it["clip_id"],
            "k": torch.from_numpy(k.astype(np.float32)),
            "text": it["text"],
            "concepts": it["concepts"],
            "ctc_ids": it["ctc_ids"],
        }


def make_collate_fn(tokenizer, max_text_tokens: int = 48):
    def _collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        t_max = max(x["k"].size(0) for x in batch)
        b = len(batch)
        k_pad = torch.zeros((b, t_max, 542), dtype=torch.float32)
        mask = torch.zeros((b, t_max), dtype=torch.bool)
        texts, concepts_l, cids = [], [], []
        ctc_flat, ctc_lens = [], []
        for i, x in enumerate(batch):
            t = x["k"].size(0)
            k_pad[i, :t] = x["k"]
            mask[i, :t] = True
            texts.append(x["text"])
            concepts_l.append(x["concepts"])
            cids.append(x["clip_id"])
            ctc_flat.extend(x["ctc_ids"])
            ctc_lens.append(len(x["ctc_ids"]))

        tok_tgt = tokenizer(
            texts, padding=True, truncation=True, max_length=max_text_tokens, return_tensors="pt"
        )
        labels = tok_tgt["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        return {
            "clip_ids": cids,
            "k": k_pad,
            "mask": mask,
            "texts": texts,
            "concepts_list": concepts_l,
            "labels": labels,
            "ctc_targets": torch.tensor(ctc_flat, dtype=torch.long),
            "ctc_target_lengths": torch.tensor(ctc_lens, dtype=torch.long),
        }
    return _collate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifest_v3.csv")
    parser.add_argument("--cache", default="cache_v3/K")
    parser.add_argument("--pretrained_encoder", default="checkpoints/conformer_pretrained.pt")
    parser.add_argument("--run_dir", default="runs/unified_slt_v3")
    parser.add_argument("--out", default="checkpoints/unified_slt_best.pt")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--no_grad_ckpt", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    run_path = Path(args.run_dir)
    run_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.manifest)
    bad_mask = df["text"].astype(str).str.contains(
        r"dpu|noA|usin|usiy|usiw|Thar|Joba|Grammar|Wish you", case=False, na=False
    )
    df = df[~bad_mask].reset_index(drop=True)
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_dv = df[df["split"] == "dev"].reset_index(drop=True)
    # Prioritize real sentence items in dev check
    df_dv_sent = df_dv[df_dv["source"].str.startswith(("isl_csltr", "islrtc_yt"))].reset_index(drop=True)
    if len(df_dv_sent) < 20:
        df_dv_sent = df_dv

    # Build clean Concept Vocab from train (keep tokens appearing >= 2 times or in sentence/INCLUDE sources)
    freq: Dict[str, int] = {}
    sent_toks = set()
    for _, r in df_tr.iterrows():
        src = str(r.get("source", ""))
        toks = str(r.get("concepts", "")).split()
        for tok in toks:
            freq[tok] = freq.get(tok, 0) + 1
            if src in ("isl_csltr", "islrtc_yt_train", "include_44"):
                sent_toks.add(tok)
    vocab_tokens = [
        k for k, v in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
        if len(k) >= 1 and (v >= 2 or k in sent_toks)
    ][:3500]
    vocab_set = set(vocab_tokens)
    df_tr = df_tr[df_tr["concepts"].astype(str).apply(lambda s: any(t in vocab_set for t in s.split()))].reset_index(drop=True)
    vocab = ConceptVocab(vocab_tokens)
    print(f"[UnifiedSLT] Clean CTC Concept Vocab: {len(vocab)} tokens | Train: {len(df_tr)} | Dev (sent): {len(df_dv_sent)}")

    lm_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(lm_name, local_files_only=True)
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    base_lm = AutoModelForSeq2SeqLM.from_pretrained(lm_name, dtype=amp_dtype, local_files_only=True)
    if not args.no_grad_ckpt:
        base_lm.gradient_checkpointing_enable()
    lm = apply_lora_to_decoder(
        base_lm, r=32, alpha=64, dropout=0.05, target_modules=["q", "k", "v", "o", "wi", "wo"]
    )

    encoder = SignConformerEncoder(in_dim=542, d_model=384, layers=6, nhead=8, ff_dim=1024, dropout=0.15)
    if args.pretrained_encoder and os.path.exists(args.pretrained_encoder):
        pt = torch.load(args.pretrained_encoder, map_location="cpu", weights_only=False)
        encoder.load_state_dict(pt["encoder_state_dict"], strict=True)
        print(f"[UnifiedSLT] Loaded Masked-Pose pretrained SignConformer from {args.pretrained_encoder}")

    model = UnifiedSignSLT(encoder=encoder, lm=lm, ctc_vocab_size=len(vocab), num_visual_tokens=32, dropout=0.15).to(device)

    tr_ds = UnifiedSentenceDataset(df_tr, vocab, cache_dir=args.cache, augment=True)
    dv_ds = UnifiedSentenceDataset(df_dv_sent, vocab, cache_dir=args.cache, augment=False)
    sample_weights = torch.tensor([s["weight"] for s in tr_ds.samples], dtype=torch.double)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(tr_ds), replacement=True)

    collate = make_collate_fn(tokenizer)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, collate_fn=collate, drop_last=True)
    dv_loader = DataLoader(dv_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if (not n.startswith("encoder.")) and ("lm" not in n) and p.requires_grad]
    lora_params = [p for n, p in model.named_parameters() if "lm" in n and p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": enc_params, "lr": 2.0e-4},
        {"params": head_params, "lr": 8.0e-4},
        {"params": lora_params, "lr": 2.2e-4},
    ], weight_decay=0.01)

    total_steps = max(1, (len(tr_loader) // args.grad_accum)) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(0.06 * total_steps)), total_steps)
    use_amp = torch.cuda.is_available()

    best_score = -1e9
    for ep in range(1, args.epochs + 1):
        # Epoch 1: calibrate random CTC/BoC/Perceiver heads on top of frozen pretrained encoder
        freeze_enc = (ep <= 1)
        for p in model.encoder.parameters():
            p.requires_grad = not freeze_enc

        model.train()
        tot_l, tot_ctc, tot_boc, tot_lm = 0.0, 0.0, 0.0, 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(tqdm(tr_loader, desc=f"Train Ep {ep}/{args.epochs}", leave=False)):
            k = batch["k"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)
            ctc_tgts = batch["ctc_targets"].to(device)
            ctc_lens = batch["ctc_target_lengths"].to(device)

            with torch.no_grad():
                ctc_logits_probe, enc_m_probe, _, _ = model.encode_visual(k, mask=mask)
                pred_concepts, _ = model.decode_ctc_concepts(ctc_logits_probe, enc_m_probe, vocab)

            prompts = []
            for gt_cs, pr_cs in zip(batch["concepts_list"], pred_concepts):
                r_draw = np.random.rand()
                if r_draw < 0.45:
                    prompts.append("Translate ISL sign video poses to fluent English:")
                    continue
                elif ep <= 3 and r_draw < 0.75:
                    chosen = [c for c in gt_cs if np.random.rand() > 0.25] or gt_cs[:1]
                else:
                    # Zero ground-truth concept prompt leak from Epoch 4 onward
                    chosen = pr_cs
                prompts.append(f"Detected ISL concepts: {', '.join(chosen) if chosen else 'none'}. Translate to fluent English:")

            tok_c = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(
                    k_542=k, mask=mask, labels=labels,
                    ctc_targets=ctc_tgts, ctc_target_lengths=ctc_lens,
                    concept_input_ids=tok_c["input_ids"],
                    concept_attention_mask=tok_c["attention_mask"],
                    ctc_weight=0.35,
                )
                loss = out["loss"] / args.grad_accum
            loss.backward()
            tot_l += float(out["loss"].item())
            tot_ctc += float(out["loss_ctc"].item())
            tot_boc += float(out["loss_boc"].item())
            tot_lm += float(out["loss_lm"].item())

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        # Validation with real CTC/BoC + Flan-T5 generation
        model.eval()
        hyps, refs, pred_cs_all, gt_cs_all = [], [], [], []
        with torch.no_grad():
            for batch in dv_loader:
                k = batch["k"].to(device)
                mask = batch["mask"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    texts, pr_cs, _ = model.translate(k, mask, tokenizer, vocab, max_new_tokens=48, num_beams=2)
                hyps.extend(texts)
                refs.extend(batch["texts"])
                pred_cs_all.extend(pr_cs)
                gt_cs_all.extend(batch["concepts_list"])

        m = compute_metrics(hyps, refs)
        wer = compute_wer(hyps, refs)
        uniq_ctc = len({c for cs in pred_cs_all for c in cs})
        tp = fp = fn = 0
        for pr, gt in zip(pred_cs_all, gt_cs_all):
            sp, sg = set(pr), set(gt)
            tp += len(sp & sg)
            fp += len(sp - sg)
            fn += len(sg - sp)
        c_f1 = round(100.0 * (2 * tp) / max(1, 2 * tp + fp + fn), 2)
        score = m["bleu_4"] + 0.35 * m["rouge_l"] - 0.25 * wer + 0.25 * c_f1

        n_b = max(1, len(tr_loader))
        print(
            f"[Ep {ep:02d}/{args.epochs:02d}] Loss={tot_l/n_b:.3f} (CTC={tot_ctc/n_b:.3f} BoC={tot_boc/n_b:.3f} LM={tot_lm/n_b:.3f}) | "
            f"Dev Concept-F1={c_f1:.1f}% (UniqCTC={uniq_ctc}) | BLEU-4={m['bleu_4']:.2f} | ROUGE-L={m['rouge_l']:.2f} | WER={wer:.2f}%"
        )
        ckpt_obj = {
            "epoch": ep,
            "model_state_dict": model.state_dict(),
            "vocab": vocab.to_dict(),
            "best_score": best_score,
            "dev_metrics": {**m, "wer": wer, "concept_f1": c_f1},
        }
        torch.save(ckpt_obj, run_path / "last.pt")
        if score > best_score:
            best_score = score
            ckpt_obj["best_score"] = best_score
            torch.save(ckpt_obj, args.out)
            print(f"  [*] Saved Best UnifiedSignSLT -> {args.out}")


if __name__ == "__main__":
    main()

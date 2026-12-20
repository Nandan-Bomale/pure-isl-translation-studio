import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import get_cosine_schedule_with_warmup

from src.data.unisign_adapter import (
    collate_unisign_batch,
    mediapipe542_to_unisign_parts,
    npy300_to_unisign_parts,
)
from src.eval.metrics import compute_metrics
from src.models.unisign_lora import UniSignLoRAModel


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class UniSignISLDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        max_length: int = 128,
        is_train: bool = False,
        preload_cache: Optional[Dict[str, np.ndarray]] = None,
        lazy_load: bool = False,
        face_dropout: float = 0.0,
    ):
        self.rows: List[Tuple[str, str, str, int]] = []
        self.cache: Dict[str, np.ndarray] = preload_cache if preload_cache is not None else {}
        self.lazy_load = lazy_load
        self.face_dropout = face_dropout
        for _, r in df.iterrows():
            cid = str(r["clip_id"])
            cp = str(r["cache_path"])
            if os.path.exists(cp):
                if (not lazy_load) and cid not in self.cache:
                    self.cache[cid] = np.load(cp)
                self.rows.append((cid, cp, str(r["text"]), int(r.get("is_sentence", 0))))
        self.max_length = max_length
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        cid, cp, text, _ = self.rows[idx]
        k_arr = np.load(cp) if (self.lazy_load and cid not in self.cache) else self.cache[cid]
        if k_arr.ndim == 2 and k_arr.shape[1] == 300:
            parts = npy300_to_unisign_parts(k_arr, max_length=self.max_length, is_train=self.is_train)
        else:
            parts = mediapipe542_to_unisign_parts(
                k_arr,
                max_length=self.max_length,
                is_train=self.is_train,
                speed_jitter=self.is_train,
                noise_std=0.012 if self.is_train else 0.0,
                face_dropout=self.face_dropout if self.is_train else 0.0,
            )
        return cid, parts, text


@torch.no_grad()
def evaluate_split(
    model: UniSignLoRAModel,
    df_split: pd.DataFrame,
    device: torch.device,
    batch_size: int = 4,
    max_length: int = 192,
    num_beams: int = 2,
    split_name: str = "dev",
    max_samples: int = 0,
    lazy_load: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    if max_samples > 0 and len(df_split) > max_samples:
        df_sub = df_split.sample(n=max_samples, random_state=42)
    else:
        df_sub = df_split

    ds = UniSignISLDataset(df_sub, max_length=max_length, is_train=False, lazy_load=lazy_load)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_unisign_batch)
    model.eval()

    hyps: List[str] = []
    refs: List[str] = []
    cids: List[str] = []

    for src_input, tgt_input in dl:
        for k in ("body", "left", "right", "face_all", "attention_mask"):
            src_input[k] = src_input[k].to(device)
        preds, _ = model.generate_text(src_input, max_new_tokens=48, num_beams=num_beams)
        hyps.extend(preds)
        refs.extend(tgt_input["gt_sentence"])
        cids.extend(src_input["name_batch"])

    metrics = compute_metrics(hyps, refs)
    examples = [
        {"clip_id": c, "ref": r, "hyp": h}
        for c, r, h in zip(cids[:12], refs[:12], hyps[:12])
    ]
    metrics["split"] = split_name
    return metrics, examples


def main() -> None:
    parser = argparse.ArgumentParser("LoRA Fine-Tune Uni-Sign on ISL (4GB VRAM Optimized)")
    parser.add_argument("--manifest", default="data/manifest_unisign_isl.csv")
    parser.add_argument("--pretrained", default="checkpoints/unisign/openasl_pose_only_slt.pth")
    parser.add_argument("--init-lora", default="")
    parser.add_argument("--out", default="checkpoints/unisign_isl_lora_best.pt")
    parser.add_argument("--report", default="report/unisign_isl_eval.json")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--grad-accum", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lr-lora", type=float, default=5e-4)
    parser.add_argument("--lr-pose", type=float, default=2e-4)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--lazy-load", action="store_true")
    parser.add_argument("--face-dropout", type=float, default=0.0)
    parser.add_argument("--dev-eval-max", type=int, default=0)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[UniSign-LoRA] Device: {device}")

    df = pd.read_csv(args.manifest)
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_dv = df[df["split"] == "dev"].reset_index(drop=True)

    print(f"[Data] Train={len(df_tr)} | Dev={len(df_dv)} (preloading RAM cache...)", flush=True)
    ram_cache: Dict[str, np.ndarray] = {}

    model = UniSignLoRAModel(
        pretrained_ckpt=args.pretrained,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        enable_grad_ckpt=(not args.eval_only) and (not args.no_grad_ckpt),
        label_smoothing=0.12,
    ).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] Trainable: {trainable_params / 1e6:.2f}M / {total_params / 1e6:.2f}M ({100.0 * trainable_params / total_params:.2f}%)")

    if args.init_lora and (not args.eval_only) and os.path.exists(args.init_lora):
        meta_init = model.load_lora_adapter(args.init_lora)
        print(f"[Init] Warm-started from existing ISL LoRA {args.init_lora} (meta={meta_init})")

    if args.eval_only:
        if os.path.exists(args.out):
            model.load_lora_adapter(args.out)
            print(f"[Eval] Loaded LoRA adapter from {args.out}")
        for sp in ["dev", "test_continuous", "test_unseen_sentences", "test_unseen_signer", "test_vocab", "test_unseen_videos"]:
            sub = df[df["split"] == sp].reset_index(drop=True)
            if len(sub) > 0:
                m, ex = evaluate_split(model, sub, device, batch_size=4, max_length=args.max_length, num_beams=4, split_name=sp, lazy_load=args.lazy_load, max_samples=args.dev_eval_max if sp != "dev" else args.dev_eval_max)
                print(f"  [{sp}] n={m['count']} | BLEU-1={m['bleu_1']} BLEU-4={m['bleu_4']} ROUGE-L={m['rouge_l']} chrF={m['chrf']}")
                for e in ex[:4]:
                    print(f"    REF: {e['ref']}  ||  HYP: {e['hyp']}")
        return

    # Baseline zero-shot check on dev subset before LoRA training
    base_m, base_ex = evaluate_split(model, df_dv, device, batch_size=4, max_length=args.max_length, num_beams=1, split_name="dev_zeroshot", max_samples=40, lazy_load=args.lazy_load)
    print(f"[Zero-Shot Dev60] BLEU-1={base_m['bleu_1']} BLEU-4={base_m['bleu_4']} ROUGE-L={base_m['rouge_l']} chrF={base_m['chrf']}")
    for e in base_ex[:3]:
        print(f"  ZS REF: {e['ref']}  ||  HYP: {e['hyp']}")

    tr_ds = UniSignISLDataset(df_tr, max_length=args.max_length, is_train=True, preload_cache=ram_cache, lazy_load=args.lazy_load, face_dropout=args.face_dropout)
    # Slightly prioritize multi-word continuous sentences (1.6x) vs single words (0.8x)
    sample_weights = [1.6 if is_s == 1 else 0.8 for (_, _, _, is_s) in tr_ds.rows]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(tr_ds), replacement=True)
    tr_dl = DataLoader(
        tr_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        collate_fn=collate_unisign_batch,
        num_workers=0,
    )

    pose_params, lora_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name:
            lora_params.append(p)
        else:
            pose_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora},
            {"params": pose_params, "lr": args.lr_pose},
        ],
        weight_decay=0.01,
    )
    steps_per_epoch = max(1, math.ceil(len(tr_dl) / args.grad_accum))
    total_steps = args.epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(10, int(0.06 * total_steps)), num_training_steps=total_steps
    )

    best_score = -1.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        # Keep pretrained ST-GCN BatchNorm2d running stats stable under small micro-batch (bs=2)
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        n_batches = 0

        for step, (src_input, tgt_input) in enumerate(tr_dl, 1):
            for k in ("body", "left", "right", "face_all", "attention_mask"):
                src_input[k] = src_input[k].to(device)

            out = model(src_input, tgt_input)
            loss = out["loss"] / args.grad_accum
            loss.backward()
            run_loss += float(out["loss"].item())
            n_batches += 1

            if step % args.grad_accum == 0 or step == len(tr_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step == 1 and epoch == 1 and torch.cuda.is_available():
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(f"[VRAM] Peak training memory after step 1: {peak_gb:.2f} GB", flush=True)
            if step % 150 == 0:
                elapsed = time.time() - t0
                eta = elapsed / step * (len(tr_dl) - step)
                print(f"  ep {epoch} step {step}/{len(tr_dl)} avg_loss={run_loss / n_batches:.4f} elapsed={elapsed:.0f}s eta={eta:.0f}s", flush=True)

        avg_loss = run_loss / max(n_batches, 1)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dev_m, dev_ex = evaluate_split(
            model, df_dv, device, batch_size=4, max_length=args.max_length, num_beams=1, split_name="dev", max_samples=args.dev_eval_max, lazy_load=args.lazy_load
        )
        score = 0.55 * dev_m["bleu_4"] + 0.45 * dev_m["rouge_l"]
        dt = time.time() - t0
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] loss={avg_loss:.4f} | "
            f"dev BLEU-1={dev_m['bleu_1']:.2f} BLEU-4={dev_m['bleu_4']:.2f} ROUGE-L={dev_m['rouge_l']:.2f} chrF={dev_m['chrf']:.2f} "
            f"| score={score:.2f} ({dt:.1f}s)",
            flush=True,
        )
        for e in dev_ex[:3]:
            print(f"    REF: {e['ref']}  ||  HYP: {e['hyp']}", flush=True)

        history.append({"epoch": epoch, "loss": round(avg_loss, 4), **{k: dev_m[k] for k in ("bleu_1", "bleu_4", "rouge_l", "chrf")}})

        if score > best_score:
            best_score = score
            model.save_lora_adapter(args.out, meta={"epoch": epoch, "dev_metrics": dev_m, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha})
            print(f"  -> Saved new best LoRA adapter to {args.out} (score={best_score:.2f})", flush=True)

    # Load best LoRA weights and evaluate all held-out test splits with beam=4
    model.load_lora_adapter(args.out)
    final_rep: Dict[str, Any] = {"zeroshot_dev60": base_m, "history": history, "splits": {}}
    print("\n=== Final Evaluation Across All Held-Out Splits (beam=4) ===")
    for sp in ["dev", "test_isign", "test_continuous", "test_unseen_sentences", "test_unseen_signer", "test_vocab", "test_unseen_videos"]:
        sub = df[df["split"] == sp].reset_index(drop=True)
        if len(sub) > 0:
            m, ex = evaluate_split(model, sub, device, batch_size=4, max_length=args.max_length, num_beams=4, split_name=sp, lazy_load=args.lazy_load, max_samples=args.dev_eval_max if sp == "test_isign" else 0)
            final_rep["splits"][sp] = {"metrics": m, "examples": ex}
            print(f"  [{sp}] n={m['count']} | BLEU-1={m['bleu_1']} BLEU-4={m['bleu_4']} ROUGE-L={m['rouge_l']} chrF={m['chrf']}")
            for e in ex[:5]:
                print(f"    REF: {e['ref']}  ||  HYP: {e['hyp']}")

    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(final_rep, f, indent=2)
    print(f"\nSaved full evaluation report to {args.report}")


if __name__ == "__main__":
    main()

import argparse
import json
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm

from src.utils import load_config, get_device
from src.data.collate import SignCollateFn
from src.models.sign_translator import SignTranslator
from src.models.lora_utils import apply_lora_to_decoder
from src.eval.metrics import compute_metrics


class MemoryMappedSignDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cache_dir: str = "cache", streams: list = None, max_frames: int = 300):
        self.df = df.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.streams = streams if streams is not None else ["V", "H", "K"]
        self.max_frames = max_frames
        self.clip_ids = self.df["clip_id"].astype(str).tolist()
        self.texts = self.df["text"].fillna("").astype(str).tolist()

    def __len__(self) -> int:
        return len(self.clip_ids)

    def __getitem__(self, idx: int):
        clip_id = self.clip_ids[idx]
        text = self.texts[idx]
        feats = {}
        for s in self.streams:
            p = self.cache_dir / s / f"{clip_id}.npy"
            arr = np.load(p, mmap_mode="r")
            f = np.array(arr, dtype=np.float32)
            if len(f) > self.max_frames:
                f = f[:self.max_frames]
            feats[s] = torch.from_numpy(f)

        return {"clip_id": clip_id, "text": text, "feats": feats}


def evaluate_checkpoint(run_dir: str, split: str = "dev", manifest_path: str = "data/manifest.csv", split_dir: str = "data/splits"):
    run_path = Path(run_dir)
    config_path = run_path / "config.yaml"
    ckpt_path = run_path / "best.pt"
    
    if not ckpt_path.exists():
        ckpt_path = run_path / "last.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No checkpoint found in {run_dir}")

    cfg = load_config(str(config_path))
    device = get_device()

    # Load tokenizer and base model
    lm_name = cfg["model"].get("lm", "google/flan-t5-base")
    tokenizer = AutoTokenizer.from_pretrained(lm_name)
    base_lm = AutoModelForSeq2SeqLM.from_pretrained(
        lm_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    
    lora_cfg = cfg["model"].get("lora", {})
    lm = apply_lora_to_decoder(
        base_lm,
        r=lora_cfg.get("r", 16),
        alpha=lora_cfg.get("alpha", 32),
        dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get("targets", ["q", "v"])
    )

    model = SignTranslator(cfg, lm).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device)
    state = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.eval()

    streams = cfg["model"]["streams"]
    df_manifest = pd.read_csv(manifest_path)

    # Filter to cached clips
    cached_ids = set()
    ref_dir = Path("cache") / streams[0]
    for f in ref_dir.glob("*.npy"):
        cid = f.stem
        if all((Path("cache") / s / f"{cid}.npy").exists() for s in streams):
            cached_ids.add(cid)

    df_cached = df_manifest[df_manifest["clip_id"].astype(str).isin(cached_ids)].reset_index(drop=True)

    # Filter by split file if available
    split_file = Path(split_dir) / f"{split}.json"
    if split_file.exists():
        with open(split_file, "r", encoding="utf-8") as f:
            target_ids = set(json.load(f))
        df_eval = df_cached[df_cached["clip_id"].isin(target_ids)].reset_index(drop=True)
    else:
        df_eval = df_cached

    if len(df_eval) == 0:
        print(f"[Warning] No split clips found for {split}. Evaluating on all {len(df_cached)} cached clips.")
        df_eval = df_cached

    collate_fn = SignCollateFn(tokenizer=tokenizer)
    eval_dataset = MemoryMappedSignDataset(df_eval, streams=streams)
    loader = DataLoader(
        eval_dataset,
        batch_size=min(cfg.get("train", {}).get("batch_size", 4), len(eval_dataset)),
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    hypotheses = []
    references = []
    clip_ids = []

    dec_cfg = cfg.get("decode", {})
    num_beams = dec_cfg.get("num_beams", 5)
    max_new_tokens = dec_cfg.get("max_new_tokens", 64)
    no_repeat_ngram_size = dec_cfg.get("no_repeat_ngram_size", 3)
    length_penalty = dec_cfg.get("length_penalty", 1.0)

    print(f"\n[Evaluation] Running inference on '{split}' split ({len(eval_dataset)} samples)...")
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Evaluating {split}"):
            feats = {k: v.to(device) for k, v in batch["feats"].items()}
            mask = batch["mask"].to(device)
            gen_ids = model.translate(
                feats=feats,
                mask=mask,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                no_repeat_ngram_size=no_repeat_ngram_size,
                length_penalty=length_penalty
            )
            hyps = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            hypotheses.extend(hyps)
            references.extend(batch["texts"])
            clip_ids.extend(batch["clip_ids"])

    metrics = compute_metrics(hypotheses, references)
    print(f"\nResults on {split}:")
    print(f"  BLEU-1:  {metrics['bleu_1']:.2f}")
    print(f"  BLEU-2:  {metrics['bleu_2']:.2f}")
    print(f"  BLEU-3:  {metrics['bleu_3']:.2f}")
    print(f"  BLEU-4:  {metrics['bleu_4']:.2f} (sig: {metrics['bleu_signature']})")
    print(f"  chrF:    {metrics['chrf']:.2f}")
    print(f"  ROUGE-L: {metrics['rouge_l']:.2f}")

    # Save metrics JSON
    metrics_file = run_path / f"metrics_{split}.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save predictions TSV
    preds_df = pd.DataFrame({
        "clip_id": clip_ids,
        "reference": references,
        "hypothesis": hypotheses
    })
    preds_file = run_path / f"predictions_{split}.tsv"
    preds_df.to_csv(preds_file, sep="\t", index=False)
    print(f"Saved predictions to {preds_file} and metrics to {metrics_file}\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str, required=True)
    parser.add_argument("--split", type=str, default="dev", choices=["dev", "test"])
    parser.add_argument("--manifest", type=str, default="data/manifest.csv")
    parser.add_argument("--splits", type=str, default="data/splits")
    args = parser.parse_args()
    evaluate_checkpoint(args.run, args.split, args.manifest, args.splits)

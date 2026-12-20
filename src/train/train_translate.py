import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm

from src.utils import load_config, set_seed, get_device
from src.data.collate import SignCollateFn
from src.models.sign_translator import SignTranslator
from src.models.lora_utils import apply_lora_to_decoder
from src.train.schedulers import get_cosine_schedule_with_warmup
from src.eval.metrics import compute_metrics


class MemoryMappedSignDataset(Dataset):
    """Direct dataframe-backed dataset loading cached multi-stream features per clip."""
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
                # Uniformly sample across full continuous sign duration instead of truncating tail
                idx_s = np.linspace(0, len(f) - 1, self.max_frames).astype(int)
                f = f[idx_s]
            feats[s] = torch.from_numpy(f)

        return {"clip_id": clip_id, "text": text, "feats": feats}


def train_translation(
    config_path: str,
    run_dir: str,
    manifest_path: str = "data/manifest.csv",
    split_dir: str = "data/splits",
    cache_dir: str = "cache",
    pretrained_encoder: Optional[str] = None,
    resume: bool = False
):
    cfg = load_config(config_path)
    set_seed(cfg.get("seed", 42))
    device = get_device()
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Tokenizer & Seq2Seq LM
    lm_name = cfg["model"].get("lm", "google/flan-t5-base")
    print(f"[Model] Loading base LM: {lm_name}...")
    tokenizer = AutoTokenizer.from_pretrained(lm_name)
    base_lm = AutoModelForSeq2SeqLM.from_pretrained(
        lm_name,
        torch_dtype=torch.bfloat16 if cfg.get("train", {}).get("precision") == "bf16" else torch.float32
    )

    # Enable gradient checkpointing on LM if configured
    if cfg.get("train", {}).get("grad_checkpointing", True):
        base_lm.gradient_checkpointing_enable()

    # Apply LoRA to LM decoder
    lora_cfg = cfg["model"].get("lora", {})
    lm = apply_lora_to_decoder(
        base_lm,
        r=lora_cfg.get("r", 16),
        alpha=lora_cfg.get("alpha", 32),
        dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get("targets", ["q", "v"])
    )

    # Build full SignTranslator
    model = SignTranslator(cfg, lm).to(device)

    # Load Stage A pretrained encoder weights if available
    if pretrained_encoder and os.path.exists(pretrained_encoder):
        print(f"[Stage A -> Stage B] Loading pretrained encoder weights from {pretrained_encoder}...")
        enc_state = torch.load(pretrained_encoder, map_location=device)
        model.load_state_dict(enc_state, strict=False)
        print("[Stage A -> Stage B] Encoder initialized from contrastive pretraining!")

    # 2. Setup Datasets & DataLoaders
    streams = cfg["model"]["streams"]
    ref_dir = Path(cache_dir) / streams[0]
    if not ref_dir.exists():
        raise RuntimeError(f"Cache dir {ref_dir} does not exist.")

    cached_ids = set()
    for f in ref_dir.glob("*.npy"):
        cid = f.stem
        if all((Path(cache_dir) / s / f"{cid}.npy").exists() for s in streams):
            cached_ids.add(cid)

    df_manifest = pd.read_csv(manifest_path)
    df_cached = df_manifest[df_manifest["clip_id"].astype(str).isin(cached_ids)].reset_index(drop=True)
    if len(df_cached) == 0:
        raise RuntimeError("No cached feature files matching manifest clips.")

    # Zero-leakage partition train / dev (strictly exclude test.json!)
    train_split_f = Path(split_dir) / "train.json"
    dev_split_f = Path(split_dir) / "dev.json"
    test_split_f = Path(split_dir) / "test.json"
    test_ids = set(json.load(open(test_split_f, "r", encoding="utf-8"))) if test_split_f.exists() else set()
    dev_ids = set(json.load(open(dev_split_f, "r", encoding="utf-8"))) if dev_split_f.exists() else set()

    if train_split_f.exists():
        train_ids = set(json.load(open(train_split_f, "r", encoding="utf-8"))) - dev_ids - test_ids
        df_train = df_cached[df_cached["clip_id"].isin(train_ids)].reset_index(drop=True)
        df_dev = df_cached[df_cached["clip_id"].isin(dev_ids)].reset_index(drop=True)
    elif dev_split_f.exists():
        df_dev = df_cached[df_cached["clip_id"].isin(dev_ids)].reset_index(drop=True)
        df_train = df_cached[~df_cached["clip_id"].isin(dev_ids | test_ids)].reset_index(drop=True)
    else:
        df_dev = pd.DataFrame()
        df_train = df_cached[~df_cached["clip_id"].isin(test_ids)].reset_index(drop=True)

    if len(df_dev) == 0 or len(df_train) == 0:
        n_train = max(1, int(len(df_cached) * 0.8))
        df_train = df_cached.iloc[:n_train].reset_index(drop=True)
        df_dev = df_cached.iloc[n_train:].reset_index(drop=True)
        if len(df_dev) == 0:
            df_dev = df_train

    print(f"[Dataset] Train clips: {len(df_train)} | Dev clips: {len(df_dev)} | Streams: {streams}")

    collate_fn = SignCollateFn(tokenizer=tokenizer, max_text_tokens=cfg.get("data", {}).get("max_text_tokens", 64))
    train_dataset = MemoryMappedSignDataset(df_train, cache_dir=cache_dir, streams=streams)
    dev_dataset = MemoryMappedSignDataset(df_dev, cache_dir=cache_dir, streams=streams)

    batch_size = min(cfg.get("train", {}).get("batch_size", 4), len(train_dataset))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=len(train_dataset) > batch_size,
        num_workers=0
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=min(batch_size, len(dev_dataset)),
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    # 3. Optimizer & Schedulers
    # Differential learning rates: newly initialized modules vs LoRA decoder
    new_params = [p for n, p in model.named_parameters() if "lm" not in n and p.requires_grad]
    lora_params = [p for n, p in model.named_parameters() if "lm" in n and p.requires_grad]

    optimizer = torch.optim.AdamW([
        {"params": new_params, "lr": float(cfg.get("train", {}).get("lr_new", 3e-4))},
        {"params": lora_params, "lr": float(cfg.get("train", {}).get("lr_lora", 2e-4))}
    ], weight_decay=cfg.get("train", {}).get("weight_decay", 0.01))

    total_epochs = cfg.get("train", {}).get("epochs", 20)
    grad_accum_steps = cfg.get("train", {}).get("grad_accum", 8)
    total_steps = max(1, (len(train_loader) // grad_accum_steps)) * total_epochs
    warmup_steps = max(1, int(total_steps * cfg.get("train", {}).get("warmup_ratio", 0.05)))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # 4. Resume logic
    start_epoch = 0
    best_dev_bleu = -1.0
    last_ckpt_path = out_dir / "last.pt"
    if resume and last_ckpt_path.exists():
        print(f"[Resume] Loading checkpoint from {last_ckpt_path}...")
        checkpoint = torch.load(last_ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_dev_bleu = checkpoint.get("best_metric", -1.0)

    # Save run config
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"\n[Training] Starting run {run_dir} from epoch {start_epoch+1} to {total_epochs}...")
    use_amp = torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    for epoch in range(start_epoch, total_epochs):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{total_epochs}")):
            feats = {k: v.to(device) for k, v in batch["feats"].items()}
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                outputs = model(feats=feats, mask=mask, labels=labels)
                loss = outputs.loss / grad_accum_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += loss.item() * grad_accum_steps

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("train", {}).get("clip_grad", 1.0))
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("train", {}).get("clip_grad", 1.0))
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        epoch_loss = running_loss / max(1, len(train_loader))

        # Dev Evaluation
        model.eval()
        hypotheses = []
        references = []
        with torch.no_grad():
            for batch in dev_loader:
                feats = {k: v.to(device) for k, v in batch["feats"].items()}
                mask = batch["mask"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    gen_ids = model.translate(
                        feats=feats,
                        mask=mask,
                        max_new_tokens=cfg.get("decode", {}).get("max_new_tokens", 64),
                        num_beams=cfg.get("decode", {}).get("num_beams", 1)  # greedy for speed
                    )
                hyps = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                hypotheses.extend(hyps)
                references.extend(batch["texts"])

        dev_metrics = compute_metrics(hypotheses, references)
        dev_bleu = dev_metrics["bleu_4"]
        print(f"[Epoch {epoch+1:02d}/{total_epochs:02d}] Loss: {epoch_loss:.4f} | Dev BLEU-4: {dev_bleu:.2f} | chrF: {dev_metrics['chrf']:.2f} | ROUGE-L: {dev_metrics['rouge_l']:.2f}")

        # Save best checkpoint (update best_dev_bleu BEFORE serializing ckpt_data!)
        is_best = dev_bleu >= best_dev_bleu
        if is_best:
            best_dev_bleu = dev_bleu
        ckpt_data = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_metric": best_dev_bleu,
            "dev_metrics": dev_metrics,
        }
        torch.save(ckpt_data, last_ckpt_path)
        if is_best:
            torch.save(ckpt_data, out_dir / "best.pt")
            print(f"[*] Best checkpoint saved to {out_dir / 'best.pt'} (Dev BLEU: {best_dev_bleu:.2f})")

    print(f"\n[Training] Run {run_dir} complete. Best Dev BLEU-4: {best_dev_bleu:.2f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/laptop.yaml")
    parser.add_argument("--run", type=str, required=True)
    parser.add_argument("--pretrained_encoder", type=str, default=None)
    parser.add_argument("--manifest", type=str, default="data/manifest.csv")
    parser.add_argument("--splits", type=str, default="data/splits")
    parser.add_argument("--cache", type=str, default="cache")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    train_translation(
        config_path=args.config,
        run_dir=args.run,
        manifest_path=args.manifest,
        split_dir=args.splits,
        cache_dir=args.cache,
        pretrained_encoder=args.pretrained_encoder,
        resume=args.resume
    )

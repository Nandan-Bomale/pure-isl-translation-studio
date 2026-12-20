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
from tqdm import tqdm

from src.utils import load_config, get_device, set_seed
from src.data.collate import SignCollateFn
from src.models.contrastive import ContrastiveSignModel
from src.eval.metrics import compute_retrieval_recall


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
                f = f[:self.max_frames]
            feats[s] = torch.from_numpy(f)

        return {"clip_id": clip_id, "text": text, "feats": feats}


@torch.no_grad()
def evaluate_retrieval(model: ContrastiveSignModel, dataloader: DataLoader, device: torch.device):
    """Compute Text-to-Video and Video-to-Text Recall@1, 5, 10."""
    model.eval()
    all_z_v = []
    all_texts = []

    for batch in dataloader:
        feats = {k: v.to(device) for k, v in batch["feats"].items()}
        mask = batch["mask"].to(device)
        z_v = model.encode_video(feats, mask)
        all_z_v.append(z_v.cpu())
        all_texts.extend(batch["texts"])

    all_z_v = torch.cat(all_z_v, dim=0)  # (N, D)
    all_z_t = model.encode_text(all_texts, device=device).cpu()  # (N, D)

    # Cosine similarity matrix (N, N): video i, text j
    sim_matrix = torch.matmul(all_z_v, all_z_t.t()).numpy()
    v2t = compute_retrieval_recall(sim_matrix, top_k=(1, 5, 10))
    t2v = compute_retrieval_recall(sim_matrix.T, top_k=(1, 5, 10))
    
    return {
        "v2t_r1": v2t["recall@1"],
        "v2t_r5": v2t["recall@5"],
        "v2t_r10": v2t["recall@10"],
        "t2v_r1": t2v["recall@1"],
        "t2v_r5": t2v["recall@5"],
        "t2v_r10": t2v["recall@10"],
    }


def train_contrastive(
    config_path: str,
    manifest_path: str = "data/manifest.csv",
    split_dir: str = "data/splits",
    cache_dir: str = "cache",
    epochs: int = 10,
    lr: float = 3e-4,
    batch_size: int = 4,
    grad_accum: int = 8,
    save_dir: str = "checkpoints"
):
    cfg = load_config(config_path)
    set_seed(cfg.get("seed", 42))
    device = get_device()
    os.makedirs(save_dir, exist_ok=True)

    streams = cfg["model"]["streams"]

    # Find all clips that have all stream features cached
    ref_dir = Path(cache_dir) / streams[0]
    if not ref_dir.exists():
        raise RuntimeError(f"Feature cache directory not found: {ref_dir}")

    cached_ids = set()
    for f in ref_dir.glob("*.npy"):
        cid = f.stem
        if all((Path(cache_dir) / s / f"{cid}.npy").exists() for s in streams):
            cached_ids.add(cid)

    # Filter manifest to only cached clips
    df_manifest = pd.read_csv(manifest_path)
    df_cached = df_manifest[df_manifest["clip_id"].astype(str).isin(cached_ids)].reset_index(drop=True)
    if len(df_cached) == 0:
        raise RuntimeError("No cached feature files found matching manifest clips.")

    print(f"[Contrastive] Found {len(df_cached)} clips with full multi-stream features: {streams}")

    # Zero-leakage train / dev partition (explicitly exclude test.json!)
    train_split_path = Path(split_dir) / "train.json"
    dev_split_path = Path(split_dir) / "dev.json"
    test_split_path = Path(split_dir) / "test.json"
    test_ids = set(json.load(open(test_split_path, "r", encoding="utf-8"))) if test_split_path.exists() else set()
    dev_ids = set(json.load(open(dev_split_path, "r", encoding="utf-8"))) if dev_split_path.exists() else set()

    if train_split_path.exists():
        train_ids = set(json.load(open(train_split_path, "r", encoding="utf-8"))) - dev_ids - test_ids
        df_train = df_cached[df_cached["clip_id"].isin(train_ids)].reset_index(drop=True)
        df_dev = df_cached[df_cached["clip_id"].isin(dev_ids)].reset_index(drop=True)
    elif dev_split_path.exists():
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

    print(f"[Contrastive] Training set: {len(df_train)} clips | Dev set: {len(df_dev)} clips")

    collate_fn = SignCollateFn(tokenizer=None)
    train_ds = MemoryMappedSignDataset(df_train, cache_dir=cache_dir, streams=streams)
    dev_ds = MemoryMappedSignDataset(df_dev, cache_dir=cache_dir, streams=streams)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=len(train_ds) > batch_size
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=min(batch_size, len(dev_ds)),
        shuffle=False,
        collate_fn=collate_fn
    )

    # Instantiate model
    model = ContrastiveSignModel(cfg).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01
    )

    use_amp = torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_score = -1.0
    print(f"\n--- Starting Stage A Contrastive Pretraining ({epochs} epochs) ---")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            feats = {k: v.to(device) for k, v in batch["feats"].items()}
            mask = batch["mask"].to(device)
            texts = batch["texts"]

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                loss, _, _ = model(feats, mask, texts)
                loss = loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item() * grad_accum

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad()

        avg_loss = total_loss / max(1, len(train_loader))

        # Evaluate on dev
        metrics = evaluate_retrieval(model, dev_loader, device)
        r_mean = (metrics["v2t_r1"] + metrics["v2t_r5"] + metrics["t2v_r1"] + metrics["t2v_r5"]) / 4.0

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] "
            f"Loss: {avg_loss:.4f} | "
            f"V2T R@1: {metrics['v2t_r1']:.1f}% R@5: {metrics['v2t_r5']:.1f}% | "
            f"T2V R@1: {metrics['t2v_r1']:.1f}% R@5: {metrics['t2v_r5']:.1f}% | "
            f"Temp: {model.logit_scale.exp().item():.2f}"
        )

        # Save last checkpoint
        torch.save(model.state_dict(), Path(save_dir) / "last_contrastive.pt")

        # Save best checkpoint & encoder weights
        if r_mean >= best_score:
            best_score = r_mean
            torch.save(model.state_dict(), Path(save_dir) / "best_contrastive.pt")
            encoder_weights = model.get_encoder_state_dict()
            torch.save(encoder_weights, Path(save_dir) / "best_encoder.pt")

    print(f"\n[Contrastive] Pretraining complete. Best Mean Recall: {best_score:.2f}%. Saved to {save_dir}/best_encoder.pt\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/laptop.yaml")
    parser.add_argument("--manifest", type=str, default="data/manifest.csv")
    parser.add_argument("--splits", type=str, default="data/splits")
    parser.add_argument("--cache", type=str, default="cache")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    train_contrastive(
        config_path=args.config,
        manifest_path=args.manifest,
        split_dir=args.splits,
        cache_dir=args.cache,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )

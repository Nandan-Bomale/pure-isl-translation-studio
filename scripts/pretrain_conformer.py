import argparse
import json
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.sign_conformer import SignConformerEncoder
from src.train.train_classifier import augment_skeleton_sequence, interpolate_dropped_hands
from src.utils import get_device, set_seed


class MaskedPoseDataset(Dataset):
    """Self-supervised continuous & lexical ISL pose dataset for Masked Pose Modeling (SignBERT style)."""

    def __init__(self, df: pd.DataFrame, cache_dir: str = "cache_v3/K", max_frames: int = 160, augment: bool = True):
        self.cache_dir = Path(cache_dir)
        self.max_frames = max_frames
        self.augment = augment
        self.items: List[np.ndarray] = []
        for cid in df["clip_id"].astype(str).tolist():
            p = self.cache_dir / f"{cid}.npy"
            if p.exists():
                arr = np.load(p).astype(np.float32)
                if len(arr) > max_frames:
                    idx = np.linspace(0, len(arr) - 1, max_frames).astype(int)
                    arr = arr[idx]
                    arr[1:, 270:540] = arr[1:, :270] - arr[:-1, :270]
                    arr[0, 270:540] = 0.0
                if arr.shape[-1] == 542 and len(arr) >= 6:
                    self.items.append(interpolate_dropped_hands(arr))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> np.ndarray:
        k = self.items[idx]
        if self.augment:
            k = augment_skeleton_sequence(k, do_mirror=None, drop_hand=None, allow_time_stretch=True)
            if np.random.rand() < 0.30:
                # Bridge CSLTR (zero face) and ISLRTC/Webcam (non-zero face)
                k[:, 153:270] = 0.0
                k[:, 423:540] = 0.0
        return k.astype(np.float32)


def collate_pose(batch: List[np.ndarray]):
    t_max = max(len(x) for x in batch)
    b = len(batch)
    k_pad = torch.zeros((b, t_max, 542), dtype=torch.float32)
    mask = torch.zeros((b, t_max), dtype=torch.bool)
    for i, x in enumerate(batch):
        t = len(x)
        k_pad[i, :t] = torch.from_numpy(x)
        mask[i, :t] = True
    return k_pad, mask


def sample_span_mask(mask: torch.Tensor, mask_prob: float = 0.25, span_len: int = 4) -> torch.Tensor:
    b, t_max = mask.shape
    span_mask = torch.zeros_like(mask)
    for i in range(b):
        valid_t = int(mask[i].sum().item())
        if valid_t < 6:
            continue
        target_m = max(2, int(round(valid_t * mask_prob)))
        covered = 0
        tries = 0
        while covered < target_m and tries < 20:
            s = int(torch.randint(0, max(1, valid_t - span_len + 1), (1,)).item())
            e = min(valid_t, s + int(torch.randint(2, span_len + 2, (1,)).item()))
            span_mask[i, s:e] = True
            covered = int(span_mask[i].sum().item())
            tries += 1
    return span_mask & mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/manifest_v3.csv")
    parser.add_argument("--cache", default="cache_v3/K")
    parser.add_argument("--out", default="checkpoints/conformer_pretrained.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    df = pd.read_csv(args.manifest)
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_dv = df[df["split"] == "dev"].reset_index(drop=True)
    print(f"[Stage 1 Pretrain] Train clips: {len(df_tr)} | Dev clips: {len(df_dv)}")

    tr_ds = MaskedPoseDataset(df_tr, cache_dir=args.cache, augment=True)
    dv_ds = MaskedPoseDataset(df_dv, cache_dir=args.cache, augment=False)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_pose)
    dv_loader = DataLoader(dv_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_pose)

    encoder = SignConformerEncoder(in_dim=542, d_model=384, layers=6, nhead=8, ff_dim=1024, dropout=0.15).to(device)
    # Reconstruct 2-frame paired coordinates + velocities cleanly after stride-2 ConvStem
    recon_head = nn.Sequential(
        nn.Linear(384, 512),
        nn.GELU(),
        nn.Linear(512, 540),
    ).to(device)

    opt = torch.optim.AdamW(list(encoder.parameters()) + list(recon_head.parameters()), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_loss = 1e9
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        encoder.train(); recon_head.train()
        tr_l = 0.0
        for k_pad, mask in tqdm(tr_loader, desc=f"Pretrain Ep {ep}/{args.epochs}", leave=False):
            k_pad, mask = k_pad.to(device), mask.to(device)
            span_m = sample_span_mask(mask)
            enc_seq, out_m = encoder(k_pad, mask=mask, mask_indices=span_m)
            # Downsample target 2x to match stride-2 encoder frames
            tgt_coords = k_pad[:, ::2, :540][:, :enc_seq.size(1), :]
            tgt_m = span_m[:, ::2][:, :enc_seq.size(1)] & out_m
            if not tgt_m.any():
                continue
            pred = recon_head(enc_seq)
            loss = F.smooth_l1_loss(pred[tgt_m], tgt_coords[tgt_m])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt.step()
            tr_l += float(loss.item())
        sched.step()

        encoder.eval(); recon_head.eval()
        dv_l = 0.0; nb = 0
        with torch.no_grad():
            for k_pad, mask in dv_loader:
                k_pad, mask = k_pad.to(device), mask.to(device)
                span_m = sample_span_mask(mask)
                enc_seq, out_m = encoder(k_pad, mask=mask, mask_indices=span_m)
                tgt_coords = k_pad[:, ::2, :540][:, :enc_seq.size(1), :]
                tgt_m = span_m[:, ::2][:, :enc_seq.size(1)] & out_m
                if tgt_m.any():
                    dv_l += float(F.smooth_l1_loss(recon_head(enc_seq)[tgt_m], tgt_coords[tgt_m]).item())
                    nb += 1
        dv_avg = dv_l / max(1, nb)
        print(f"[Pretrain Ep {ep:02d}/{args.epochs:02d}] Train L1={tr_l/max(1,len(tr_loader)):.4f} | Dev Masked L1={dv_avg:.4f}")
        if dv_avg < best_loss:
            best_loss = dv_avg
            torch.save({"encoder_state_dict": encoder.state_dict(), "best_loss": best_loss, "epoch": ep}, args.out)
            print(f"  [*] Saved pretrained SignConformer -> {args.out}")


if __name__ == "__main__":
    main()

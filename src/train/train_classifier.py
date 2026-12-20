import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.utils import load_config, set_seed, get_device
from src.models.sign_classifier import SignActionClassifier


def interpolate_dropped_hands(k_arr: np.ndarray) -> np.ndarray:
    """Linearly interpolate short missing-hand gaps using visibility flags (dims 540, 541)."""
    if k_arr.shape[-1] != 542 or len(k_arr) < 3:
        return k_arr
    out = k_arr.copy()
    # Left hand coords: [27..90), Right hand coords: [90..153)
    for vis_idx, c_start, c_end in [(540, 27, 90), (541, 90, 153)]:
        vis = out[:, vis_idx] > 0.5
        if vis.any() and not vis.all():
            valid_idx = np.where(vis)[0]
            all_idx = np.arange(len(out))
            # Only interpolate internal gaps (between first and last detected frame)
            first, last = valid_idx[0], valid_idx[-1]
            interp_mask = (~vis) & (all_idx > first) & (all_idx < last)
            if interp_mask.any():
                for col in range(c_start, c_end):
                    out[interp_mask, col] = np.interp(all_idx[interp_mask], valid_idx, out[valid_idx, col])
                out[interp_mask, vis_idx] = 1.0
    # Recompute velocity after interpolation
    out[1:, 270:540] = out[1:, :270] - out[:-1, :270]
    out[0, 270:540] = 0.0
    return out


def mirror_skeleton_sequence(k_arr: np.ndarray) -> np.ndarray:
    """Horizontally mirror a (T, 542) Stream-K sequence (x -> -x, swap Left <-> Right pose & hand channels)."""
    out = k_arr.copy()
    t_len = out.shape[0]
    coords = out[:, :270].reshape(t_len, 90, 3)
    # Negate x coordinates
    coords[:, :, 0] = -coords[:, :, 0]
    # Swap symmetric upper-pose pairs: (1,2) shoulders, (3,4) elbows, (5,6) wrists, (7,8) hips
    for i, j in [(1, 2), (3, 4), (5, 6), (7, 8)]:
        tmp = coords[:, i, :].copy()
        coords[:, i, :] = coords[:, j, :]
        coords[:, j, :] = tmp
    # Swap Left Hand [9:30] <-> Right Hand [30:51]
    lh_tmp = coords[:, 9:30, :].copy()
    coords[:, 9:30, :] = coords[:, 30:51, :]
    coords[:, 30:51, :] = lh_tmp

    flat_coords = coords.reshape(t_len, 270)
    out[:, :270] = flat_coords
    # Swap LH/RH visibility flags
    v0 = out[:, 540].copy()
    out[:, 540] = out[:, 541]
    out[:, 541] = v0
    # Recompute velocity
    out[0, 270:540] = 0.0
    if t_len > 1:
        out[1:, 270:540] = flat_coords[1:] - flat_coords[:-1]
    return out


def augment_skeleton_sequence(
    k_arr: np.ndarray,
    do_mirror: Optional[bool] = None,
    drop_hand: Optional[str] = None,
    allow_time_stretch: bool = True,
) -> np.ndarray:
    """Apply physically consistent spatial, framing & single-hand augmentations to a (T, 542) Stream-K array."""
    k = k_arr.astype(np.float32).copy()
    # 0. Synchronized horizontal mirror (makes classifier invariant to self-view webcam vs non-mirrored camera)
    if do_mirror is None:
        do_mirror = bool(np.random.rand() < 0.45)
    if do_mirror:
        k = mirror_skeleton_sequence(k)
    t_len = k.shape[0]

    # 1. Temporal speed perturbation (0.8x to 1.25x) when frame-locked to K
    if allow_time_stretch and t_len >= 6 and np.random.rand() < 0.7:
        speed = np.random.uniform(0.8, 1.25)
        new_t = max(4, min(300, int(round(t_len / speed))))
        if new_t != t_len:
            ten = torch.from_numpy(k[:, :270]).transpose(0, 1).unsqueeze(0)  # (1, 270, T)
            ten_rs = F.interpolate(ten, size=new_t, mode="linear", align_corners=False)
            coords = ten_rs.squeeze(0).transpose(0, 1).numpy()

            vis_ten = torch.from_numpy(k[:, 540:542]).transpose(0, 1).unsqueeze(0)
            vis_rs = F.interpolate(vis_ten, size=new_t, mode="nearest")
            vis = vis_rs.squeeze(0).transpose(0, 1).numpy()

            k = np.zeros((new_t, 542), dtype=np.float32)
            k[:, :270] = coords
            k[:, 540:542] = vis
            t_len = new_t

    coords = k[:, :270].reshape(t_len, 90, 3)

    # 1b. Desk-webcam / studio framing robustness: drop inactive resting hand or lower hips
    if drop_hand == "LH":
        coords[:, 9:30, :] = 0.0
        k[:, 540] = 0.0
    elif drop_hand == "RH":
        coords[:, 30:51, :] = 0.0
        k[:, 541] = 0.0

    if np.random.rand() < 0.35:
        coords[:, 7:9, :] = 0.0  # Hips cropped off bottom in laptop webcam / medium shot

    # 2. Random 2D rotation around mid-shoulder origin (-12 deg to +12 deg)
    if np.random.rand() < 0.7:
        deg = np.random.uniform(-12.0, 12.0)
        rad = np.deg2rad(deg)
        c, s = np.cos(rad), np.sin(rad)
        x = coords[:, :, 0]
        y = coords[:, :, 1]
        coords[:, :, 0] = c * x - s * y
        coords[:, :, 1] = s * x + c * y

    # 3. Random isotropic scale + slight translation
    if np.random.rand() < 0.7:
        scale = np.random.uniform(0.85, 1.18)
        coords *= scale
        shift = np.random.uniform(-0.04, 0.04, size=(1, 1, 3)).astype(np.float32)
        shift[:, :, 2] = 0.0
        nonzero_mask = (np.abs(coords).sum(axis=-1, keepdims=True) > 1e-6)
        coords = np.where(nonzero_mask, coords + shift, coords)

    # 4. Gaussian jitter
    if np.random.rand() < 0.7:
        noise = np.random.normal(0.0, 0.012, size=coords.shape).astype(np.float32)
        nonzero_mask = (np.abs(coords).sum(axis=-1, keepdims=True) > 1e-6)
        coords = np.where(nonzero_mask, coords + noise, coords)

    # 5. Random frame cutout (drop 1-2 frames)
    if t_len > 10 and np.random.rand() < 0.4:
        drop_n = np.random.randint(1, max(2, t_len // 10))
        drop_idx = np.random.choice(t_len, size=drop_n, replace=False)
        coords[drop_idx] = 0.0
        k[drop_idx, 540:542] = 0.0

    # Flatten back and recompute consistent first-order velocity
    flat_coords = coords.reshape(t_len, 270)
    k[:, :270] = flat_coords
    k[0, 270:540] = 0.0
    if t_len > 1:
        k[1:, 270:540] = flat_coords[1:] - flat_coords[:-1]
    return k


class SignClassificationDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        label_to_idx: Dict[str, int],
        cache_dir: str = "cache",
        streams: List[str] = None,
        max_frames: int = 300,
        augment: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.streams = streams if streams is not None else ["K"]
        self.max_frames = max_frames
        self.augment = augment
        self.clip_ids = self.df["clip_id"].astype(str).tolist()
        self.labels = [label_to_idx[t] for t in self.df["text"].astype(str).tolist()]

        # Preload & clean once in RAM for 20x faster epochs
        self.cached_items: List[Dict[str, np.ndarray]] = []
        self.idle_hand_hints: List[Optional[str]] = []
        for cid in self.clip_ids:
            feats = {}
            for s in self.streams:
                p = self.cache_dir / s / f"{cid}.npy"
                arr = np.load(p).astype(np.float32)
                if len(arr) > self.max_frames:
                    # Uniformly sample across full sign duration instead of truncating
                    idx = np.linspace(0, len(arr) - 1, self.max_frames).astype(int)
                    arr = arr[idx]
                if s == "K" and arr.shape[-1] == 542:
                    arr = interpolate_dropped_hands(arr)
                feats[s] = arr
            hint = None
            k_a = feats.get("K")
            if k_a is None and (self.cache_dir / "K" / f"{cid}.npy").exists():
                k_a = np.load(self.cache_dir / "K" / f"{cid}.npy").astype(np.float32)
            if k_a is not None and k_a.shape[-1] == 542:
                lh_v = float(np.linalg.norm(k_a[:, 297:360], axis=-1).mean())
                rh_v = float(np.linalg.norm(k_a[:, 360:423], axis=-1).mean())
                if lh_v < 0.50 * max(rh_v, 1e-6):
                    hint = "LH"
                elif rh_v < 0.50 * max(lh_v, 1e-6):
                    hint = "RH"
            self.idle_hand_hints.append(hint)
            self.cached_items.append(feats)

    def __len__(self) -> int:
        return len(self.clip_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        raw = self.cached_items[idx]
        feats = {}
        has_v = "V" in self.streams
        # Decide coordinated cross-stream augmentation once per clip
        do_mirror = bool(self.augment and (np.random.rand() < (0.25 if has_v else 0.45)))
        idle_hint = self.idle_hand_hints[idx]
        drop_hand: Optional[str] = None
        if self.augment and idle_hint is not None and np.random.rand() < 0.60:
            drop_hand = ("RH" if idle_hint == "LH" else "LH") if do_mirror else idle_hint

        both_vh_drop = bool(self.augment and has_v and ("H" in self.streams) and np.random.rand() < 0.15)
        drop_v = bool(both_vh_drop or (self.augment and has_v and len(self.streams) > 1 and (do_mirror or np.random.rand() < 0.25)))
        drop_h = bool(both_vh_drop or (self.augment and ("H" in self.streams) and len(self.streams) > 1 and (np.random.rand() < 0.20)))

        for s in self.streams:
            arr = raw[s].copy()
            if self.augment:
                if s == "K" and arr.shape[-1] == 542:
                    arr = augment_skeleton_sequence(
                        arr,
                        do_mirror=do_mirror,
                        drop_hand=drop_hand,
                        allow_time_stretch=(len(self.streams) == 1),
                    )
                elif s == "H":
                    if do_mirror and arr.shape[-1] == 768:
                        arr = np.concatenate([arr[:, 384:], arr[:, :384]], axis=-1)
                    if drop_hand == "LH" and arr.shape[-1] == 768:
                        arr[:, :384] = 0.0
                    elif drop_hand == "RH" and arr.shape[-1] == 768:
                        arr[:, 384:] = 0.0
                    if drop_h:
                        arr.fill(0.0)
                    else:
                        arr = arr + np.random.normal(0.0, 0.05, size=arr.shape).astype(np.float32)
                elif s == "V":
                    if drop_v:
                        arr.fill(0.0)
                    else:
                        arr = arr + np.random.normal(0.0, 0.05, size=arr.shape).astype(np.float32)
            feats[s] = torch.from_numpy(arr)
        return {"feats": feats, "label": self.labels[idx]}


def collate_cls(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    streams = list(batch[0]["feats"].keys())
    out_feats = {}
    ref_s = "K" if "K" in streams else streams[0]
    bs = len(batch)
    max_len_ref = max(item["feats"][ref_s].size(0) for item in batch)
    mask = torch.zeros((bs, max_len_ref), dtype=torch.bool)

    for s in streams:
        max_len = max(item["feats"][s].size(0) for item in batch)
        dim = batch[0]["feats"][s].size(1)
        padded = torch.zeros((bs, max_len, dim), dtype=torch.float32)
        for i, item in enumerate(batch):
            t = item["feats"][s].size(0)
            padded[i, :t] = item["feats"][s]
            if s == ref_s:
                mask[i, :t] = True
        out_feats[s] = padded

    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    return {"feats": out_feats, "mask": mask, "labels": labels}


@torch.no_grad()
def evaluate_classifier(
    model: SignActionClassifier,
    loader: DataLoader,
    device: torch.device,
    return_prf: bool = False,
) -> Any:
    model.eval()
    correct_1 = 0
    correct_3 = 0
    total = 0
    total_loss = 0.0
    all_preds, all_labels = [], []
    for batch in loader:
        feats = {s: v.to(device) for s, v in batch["feats"].items()}
        mask = batch["mask"].to(device)
        labels = batch["labels"].to(device)
        logits, loss = model(feats, mask=mask, labels=labels, label_smoothing=0.0)
        total_loss += float(loss.item()) * labels.size(0)
        preds_1 = logits.argmax(dim=-1)
        correct_1 += int((preds_1 == labels).sum().item())
        top3 = torch.topk(logits, k=min(3, logits.size(-1)), dim=-1).indices
        correct_3 += int((top3 == labels.unsqueeze(-1)).any(dim=-1).sum().item())
        total += labels.size(0)
        if return_prf:
            all_preds.append(preds_1.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    top1 = 100.0 * correct_1 / max(total, 1)
    top3 = 100.0 * correct_3 / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    if not return_prf:
        return top1, top3, avg_loss
    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    from sklearn.metrics import precision_recall_fscore_support
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {
        "top1": round(top1, 2),
        "top3": round(top3, 2),
        "loss": round(avg_loss, 4),
        "macro_precision": round(float(mp * 100.0), 2),
        "macro_recall": round(float(mr * 100.0), 2),
        "macro_f1": round(float(mf1 * 100.0), 2),
        "weighted_f1": round(float(wf1 * 100.0), 2),
    }


def train_classifier(
    manifest_path: str,
    split_dir: str,
    cache_dir: str,
    out_path: str,
    streams: List[str] = None,
    fusion: str = "concat",
    epochs: int = 80,
    batch_size: int = 16,
    lr: float = 5e-4,
    d_model: int = 256,
    layers: int = 4,
    heads: int = 8,
    dropout: float = 0.25,
    stride_k: int = 2,
    seed: int = 42,
):
    set_seed(seed)
    device = get_device()
    streams = streams or ["K"]

    df = pd.read_csv(manifest_path)
    # Filter to cached clips
    valid_mask = df["clip_id"].astype(str).apply(
        lambda cid: all((Path(cache_dir) / s / f"{cid}.npy").exists() for s in streams)
    )
    df = df[valid_mask].reset_index(drop=True)

    # Load splits
    split_ids = {}
    for sp in ["train", "dev", "test"]:
        sp_f = Path(split_dir) / f"{sp}.json"
        if sp_f.exists():
            with open(sp_f, "r") as f:
                split_ids[sp] = set(json.load(f))
        else:
            split_ids[sp] = set()

    if split_ids["train"] and split_ids["test"]:
        df_train = df[df["clip_id"].isin(split_ids["train"])].reset_index(drop=True)
        df_dev = df[df["clip_id"].isin(split_ids["dev"])].reset_index(drop=True)
        df_test = df[df["clip_id"].isin(split_ids["test"])].reset_index(drop=True)
        if len(df_dev) == 0:
            df_dev = df_test
    else:
        # Stratified 80/10/10 per class
        tr_list, dv_list, te_list = [], [], []
        for _, grp in df.groupby("text"):
            grp = grp.sample(frac=1.0, random_state=seed)
            n = len(grp)
            nt = max(1, int(round(n * 0.8)))
            nd = max(0, int(round(n * 0.1)))
            if n >= 3 and nt + nd >= n:
                nt = n - 2
                nd = 1
            tr_list.append(grp.iloc[:nt])
            dv_list.append(grp.iloc[nt : nt + nd] if nd > 0 else grp.iloc[nt:])
            te_list.append(grp.iloc[nt + nd :] if (nt + nd) < n else grp.iloc[-1:])
        df_train = pd.concat(tr_list, ignore_index=True)
        df_dev = pd.concat(dv_list, ignore_index=True)
        df_test = pd.concat(te_list, ignore_index=True)

    class_names = sorted(df_train["text"].astype(str).unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(class_names)}

    # Keep only classes present in train
    df_dev = df_dev[df_dev["text"].isin(label_to_idx)].reset_index(drop=True)
    df_test = df_test[df_test["text"].isin(label_to_idx)].reset_index(drop=True)

    print(
        f"[TrainClassifier] Classes={len(class_names)} | Train={len(df_train)} | Dev={len(df_dev)} | Test={len(df_test)} | Streams={streams}"
    )

    train_ds = SignClassificationDataset(df_train, label_to_idx, cache_dir=cache_dir, streams=streams, max_frames=128, augment=True)
    dev_ds = SignClassificationDataset(df_dev, label_to_idx, cache_dir=cache_dir, streams=streams, max_frames=128, augment=False)
    test_ds = SignClassificationDataset(df_test, label_to_idx, cache_dir=cache_dir, streams=streams, max_frames=128, augment=False)

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True, collate_fn=collate_cls)
    dev_loader = DataLoader(dev_ds, batch_size=min(batch_size, len(dev_ds)), shuffle=False, collate_fn=collate_cls)
    test_loader = DataLoader(test_ds, batch_size=min(batch_size, len(test_ds)), shuffle=False, collate_fn=collate_cls)

    cfg = {
        "model": {
            "d_model": d_model,
            "layers": layers,
            "heads": heads,
            "ff": d_model * 4,
            "dropout": dropout,
            "fusion": fusion,
            "streams": streams,
        }
    }
    stem_strides = {"V": 1, "H": stride_k, "K": stride_k}
    model = SignActionClassifier(cfg, class_names=class_names, stem_strides=stem_strides).to(device)
    ema_model = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.65)
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    best_score = (-1.0, -1e9)
    best_dev_acc = -1.0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            feats = {s: v.to(device) for s, v in batch["feats"].items()}
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad()
            _, loss = model(feats, mask=mask, labels=labels, label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()
        if epoch >= 5:
            ema_model.update_parameters(model)

        eval_net = ema_model.module if epoch >= 15 else model
        dev_top1, dev_top3, dev_loss = evaluate_classifier(eval_net, dev_loader, device)
        cur_score = (round(dev_top1, 4), -dev_loss)
        if cur_score > best_score:
            best_score = cur_score
            best_dev_acc = dev_top1
            test_stats = evaluate_classifier(eval_net, test_loader, device, return_prf=True)
            test_top1, test_top3 = test_stats["top1"], test_stats["top3"]
            torch.save(
                {
                    "model_state_dict": eval_net.state_dict(),
                    "class_names": class_names,
                    "cfg": cfg,
                    "stem_strides": stem_strides,
                    "stream_dims": dict(eval_net.stream_dims),
                    "dev_top1": dev_top1,
                    "dev_loss": dev_loss,
                    "test_top1": test_top1,
                    "test_top3": test_top3,
                    "test_stats": test_stats,
                },
                out_path,
            )

        if epoch % 10 == 0 or epoch == epochs:
            test_top1, test_top3, _ = evaluate_classifier(eval_net, test_loader, device)
            print(
                f"Epoch {epoch:03d}/{epochs} | Loss={total_loss/max(len(train_loader),1):.4f} "
                f"| Dev Top1={dev_top1:.2f}% (loss={dev_loss:.3f}) | Test Top1={test_top1:.2f}% (Top3={test_top3:.2f}%) | Best Dev={best_dev_acc:.2f}%"
            )

    ckpt = torch.load(out_path, map_location=device, weights_only=False)
    ts = ckpt.get("test_stats", {})
    print(
        f"\n[Final Best Checkpoint] Saved to {out_path}\n"
        f"  Dev Top-1 Accuracy : {ckpt['dev_top1']:.2f}%\n"
        f"  Test Top-1 / Top-3 : {ckpt['test_top1']:.2f}% / {ckpt['test_top3']:.2f}%\n"
        f"  Macro P / R / F1   : {ts.get('macro_precision', 0):.2f}% / {ts.get('macro_recall', 0):.2f}% / {ts.get('macro_f1', 0):.2f}%"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--splits", type=str, required=True)
    parser.add_argument("--cache", type=str, default="cache")
    parser.add_argument("--out", type=str, default="checkpoints/best_classifier.pt")
    parser.add_argument("--streams", nargs="+", default=["K"])
    parser.add_argument("--fusion", type=str, default="concat")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--stride_k", type=int, default=2)
    args = parser.parse_args()
    train_classifier(
        manifest_path=args.manifest,
        split_dir=args.splits,
        cache_dir=args.cache,
        out_path=args.out,
        streams=args.streams,
        fusion=args.fusion,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        d_model=args.d_model,
        layers=args.layers,
        stride_k=args.stride_k,
    )

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.sign_classifier import SignActionClassifier, enrich_stream_k_with_handshape
from src.train.schedulers import get_cosine_schedule_with_warmup
from src.train.train_classifier import interpolate_dropped_hands, mirror_skeleton_sequence
from src.utils import get_device, load_config, set_seed


class CSLTRSentenceDataset(Dataset):
    def __init__(
        self,
        clip_ids: List[str],
        id_to_label: Dict[str, int],
        cache_dir: str = "cache_csltr/K",
        augment: bool = False,
        repeat: int = 1,
    ):
        self.clip_ids = clip_ids * repeat
        self.id_to_label = id_to_label
        self.cache_dir = Path(cache_dir)
        self.augment = augment
        self.items = []
        for cid in self.clip_ids:
            fp = self.cache_dir / f"{cid}.npy"
            if fp.exists():
                lbl = self.id_to_label.get(cid)
                if lbl is not None:
                    self.items.append((fp, lbl))
        print(f"[Dataset] Loaded {len(self.items)} valid items (augment={augment})")

    def __len__(self) -> int:
        return len(self.items)

    def _augment_k(self, arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        t = len(out)
        # 1. Random speed stretch [0.85, 1.15]
        if np.random.rand() < 0.65 and t >= 8:
            speed = float(np.random.uniform(0.85, 1.15))
            nt = max(6, int(round(t / speed)))
            coords = out[:, :270]
            ten = torch.from_numpy(coords).transpose(0, 1).unsqueeze(0)
            resampled = F.interpolate(ten, size=nt, mode="linear", align_corners=False).squeeze(0).transpose(0, 1).numpy()
            vis = out[:, 540:542]
            vten = torch.from_numpy(vis).transpose(0, 1).unsqueeze(0)
            res_vis = F.interpolate(vten, size=nt, mode="nearest").squeeze(0).transpose(0, 1).numpy()
            out = np.zeros((nt, 542), dtype=np.float32)
            out[:, :270] = resampled
            out[:, 540:542] = res_vis
            out[1:, 270:540] = resampled[1:] - resampled[:-1]
            out[0, 270:540] = 0.0

        # 2. Random torso/hand position jitter
        if np.random.rand() < 0.60:
            dx = float(np.random.uniform(-0.04, 0.04))
            dy = float(np.random.uniform(-0.04, 0.04))
            c = out[:, :270].reshape(len(out), 90, 3)
            nz = np.abs(c).sum(axis=-1) > 1e-5
            c[:, :, 0] = np.where(nz, c[:, :, 0] + dx, 0.0)
            c[:, :, 1] = np.where(nz, c[:, :, 1] + dy, 0.0)
            out[:, :270] = c.reshape(len(out), 270)

        # 3. Random Gaussian jitter on coordinates
        if np.random.rand() < 0.50:
            noise = np.random.normal(0, 0.008, size=out[:, :270].shape).astype(np.float32)
            mask_nz = (np.abs(out[:, :270]) > 1e-5).astype(np.float32)
            out[:, :270] += noise * mask_nz

        return out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        fp, label = self.items[idx]
        arr = np.load(fp).astype(np.float32)
        if len(arr) > 160:
            idx_sub = np.linspace(0, len(arr) - 1, 160).astype(int)
            arr = arr[idx_sub]
            arr[1:, 270:540] = arr[1:, :270] - arr[:-1, :270]
            arr[0, 270:540] = 0.0
        arr = interpolate_dropped_hands(arr)
        if self.augment:
            arr = self._augment_k(arr)
        return {"k": torch.from_numpy(arr), "label": label}


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    max_t = max(x["k"].shape[0] for x in batch)
    b = len(batch)
    k_pad = torch.zeros((b, max_t, 542), dtype=torch.float32)
    mask = torch.zeros((b, max_t), dtype=torch.bool)
    labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
    for i, x in enumerate(batch):
        t = x["k"].shape[0]
        k_pad[i, :t] = x["k"]
        mask[i, :t] = True
    return {"k": k_pad, "mask": mask, "labels": labels}


def main():
    set_seed(42)
    device = get_device()
    cfg = load_config("configs/include_v2.yaml")
    cfg["model"]["streams"] = ["K"]
    cfg["model"]["d_model"] = 256
    cfg["model"]["layers"] = 3
    cfg["model"]["heads"] = 8
    cfg["model"]["ff"] = 1024

    manifest = pd.read_csv("data/manifest_csltr.csv")
    class_names = sorted(manifest["text"].unique())
    num_classes = len(class_names)
    print(f"[CSLTR] Unique sentence classes: {num_classes}")

    clip2text = dict(zip(manifest["clip_id"], manifest["text"]))
    text2label = {t: i for i, t in enumerate(class_names)}
    id2label = {cid: text2label[txt] for cid, txt in clip2text.items()}

    with open("data/splits_csltr/train.json") as f:
        tr_ids = json.load(f)
    with open("data/splits_csltr/dev.json") as f:
        dv_ids = json.load(f)
    with open("data/splits_csltr/test.json") as f:
        te_ids = json.load(f)

    # Oversample train 4x with diverse augmentations
    tr_ds = CSLTRSentenceDataset(tr_ids, id2label, augment=True, repeat=4)
    dv_ds = CSLTRSentenceDataset(dv_ids, id2label, augment=False)
    te_ds = CSLTRSentenceDataset(te_ids, id2label, augment=False)

    tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=True, collate_fn=collate_fn)
    dv_loader = DataLoader(dv_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)
    te_loader = DataLoader(te_ds, batch_size=16, shuffle=False, collate_fn=collate_fn)

    # Initialize model
    model = SignActionClassifier(
        cfg=cfg,
        class_names=class_names,
        stream_dims={"K": 838},
        stem_strides={"K": 2},
    ).to(device)

    # Transfer pretrained representation from best_include_cls.pt
    pretrain_path = "checkpoints/best_include_cls.pt"
    if os.path.exists(pretrain_path):
        pt = torch.load(pretrain_path, map_location=device, weights_only=False)
        sd = pt["model_state_dict"]
        # Transfer all common layers except final prototypes
        model_sd = model.state_dict()
        transferred = 0
        for k, v in sd.items():
            if k in model_sd and v.shape == model_sd[k].shape and "prototypes" not in k:
                model_sd[k] = v
                transferred += 1
        model.load_state_dict(model_sd)
        print(f"[CSLTR] Transferred {transferred} layers from {pretrain_path}")

    # Training setup
    epochs = 35
    total_steps = len(tr_loader) * epochs
    base_params = [p for n, p in model.named_parameters() if ("prototypes" not in n and "logit_scale" not in n)]
    head_params = [model.prototypes, model.logit_scale]
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": 1.5e-4},
            {"params": head_params, "lr": 8.0e-4},
        ],
        weight_decay=0.015,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.10)

    best_dev_acc = 0.0
    out_ckpt = "checkpoints/best_csltr_sentences.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss, correct, total = 0.0, 0, 0
        for batch in tr_loader:
            k = batch["k"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits, _ = model({"K": k}, mask=mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            tot_loss += float(loss.item()) * len(labels)
            preds = logits.argmax(dim=-1)
            correct += int((preds == labels).sum().item())
            total += len(labels)

        tr_acc = correct / max(total, 1)

        # Validation
        model.eval()
        dv_correct, dv_total = 0, 0
        top3_correct = 0
        with torch.no_grad():
            for batch in dv_loader:
                k = batch["k"].to(device)
                mask = batch["mask"].to(device)
                labels = batch["labels"].to(device)
                logits, _ = model({"K": k}, mask=mask)
                preds = logits.argmax(dim=-1)
                dv_correct += int((preds == labels).sum().item())
                top3_preds = logits.topk(3, dim=-1).indices
                top3_correct += int(top3_preds.eq(labels.unsqueeze(-1)).any(dim=-1).sum().item())
                dv_total += len(labels)

        dv_acc = dv_correct / max(dv_total, 1)
        dv_top3 = top3_correct / max(dv_total, 1)

        print(f"Ep {epoch:02d}/{epochs:02d} | Train Acc: {tr_acc*100:.1f}% | Dev Top1: {dv_acc*100:.1f}% | Dev Top3: {dv_top3*100:.1f}%")

        if dv_acc > best_dev_acc:
            best_dev_acc = dv_acc
            # Test set evaluation
            te_correct, te_total, te_top3 = 0, 0, 0
            with torch.no_grad():
                for batch in te_loader:
                    k = batch["k"].to(device)
                    mask = batch["mask"].to(device)
                    labels = batch["labels"].to(device)
                    logits, _ = model({"K": k}, mask=mask)
                    preds = logits.argmax(dim=-1)
                    te_correct += int((preds == labels).sum().item())
                    top3_preds = logits.topk(3, dim=-1).indices
                    te_top3 += int(top3_preds.eq(labels.unsqueeze(-1)).any(dim=-1).sum().item())
                    te_total += len(labels)
            te_acc = te_correct / max(te_total, 1)
            te_top3_acc = te_top3 / max(te_total, 1)
            print(f"  [*] Best Dev: {best_dev_acc*100:.1f}% | Test Top1: {te_acc*100:.1f}% | Test Top3: {te_top3_acc*100:.1f}% -> Saved {out_ckpt}")

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "cfg": cfg,
                "stem_strides": {"K": 2},
                "stream_dims": {"K": 838},
                "dev_top1": dv_acc * 100.0,
                "dev_top3": dv_top3 * 100.0,
                "test_top1": te_acc * 100.0,
                "test_top3": te_top3_acc * 100.0,
            }, out_ckpt)

    print(f"\n[Finished] Best Dev Top1: {best_dev_acc*100:.1f}%")


if __name__ == "__main__":
    main()

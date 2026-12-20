import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.models.sign_classifier import SignActionClassifier
from src.train.train_classifier import SignClassificationDataset, collate_cls


def load_model(path: str, device: torch.device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = SignActionClassifier(
        ck["cfg"],
        ck["class_names"],
        stream_dims=ck.get("stream_dims"),
        stem_strides=ck.get("stem_strides"),
    ).to(device)
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    return m, ck


def evaluate_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_vhk, ck = load_model("checkpoints/best_include_vhk_cls.pt", device)
    m_vk, _ = load_model("checkpoints/best_include_vk_cls.pt", device)
    m_hk, _ = load_model("checkpoints/best_include_hk_cls.pt", device)
    m_k, _ = load_model("checkpoints/best_include_cls.pt", device)
    m_v, _ = load_model("checkpoints/best_include_v_cls.pt", device)
    m_h, _ = load_model("checkpoints/best_include_h_cls.pt", device)

    df = pd.read_csv("data/manifest_include.csv")
    with open("data/splits_include/test.json", "r") as f:
        test_ids = set(json.load(f))
    df_test = df[df["clip_id"].astype(str).isin(test_ids) & df["text"].isin(ck["class_names"])].reset_index(drop=True)
    l2i = {c: i for i, c in enumerate(ck["class_names"])}
    ds = SignClassificationDataset(df_test, l2i, cache_dir="cache_include", streams=["V", "H", "K"], max_frames=128, augment=False)
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=collate_cls)

    p_vhk, p_vk, p_hk, p_k, p_v, p_h, y = [], [], [], [], [], [], []
    with torch.no_grad():
        for b in loader:
            V, H, K, M = b["feats"]["V"].to(device), b["feats"]["H"].to(device), b["feats"]["K"].to(device), b["mask"].to(device)
            p_vhk.append(torch.softmax(m_vhk({"V": V, "H": H, "K": K}, mask=M)[0], dim=-1).cpu().numpy())
            p_vk.append(torch.softmax(m_vk({"V": V, "K": K}, mask=M)[0], dim=-1).cpu().numpy())
            p_hk.append(torch.softmax(m_hk({"H": H, "K": K}, mask=M)[0], dim=-1).cpu().numpy())
            p_k.append(torch.softmax(m_k({"K": K}, mask=M)[0], dim=-1).cpu().numpy())
            p_v.append(torch.softmax(m_v({"V": V}, mask=M)[0], dim=-1).cpu().numpy())
            p_h.append(torch.softmax(m_h({"H": H}, mask=M)[0], dim=-1).cpu().numpy())
            y.append(b["labels"].numpy())

    p_vhk, p_vk, p_hk, p_k, p_v, p_h, y = map(np.concatenate, [p_vhk, p_vk, p_hk, p_k, p_v, p_h, y])
    p_ens = 0.32 * p_vhk + 0.20 * p_vk + 0.20 * p_hk + 0.18 * p_k + 0.06 * p_h + 0.04 * p_v

    def metrics(p):
        from sklearn.metrics import precision_recall_fscore_support
        preds = p.argmax(-1)
        top1 = float((preds == y).mean() * 100.0)
        top3 = float(np.mean([y[i] in np.argsort(-p[i])[:3] for i in range(len(y))]) * 100.0)
        mp, mr, mf1, _ = precision_recall_fscore_support(y, preds, average="macro", zero_division=0)
        wp, wr, wf1, _ = precision_recall_fscore_support(y, preds, average="weighted", zero_division=0)
        return {
            "top1": round(top1, 2),
            "top3": round(top3, 2),
            "macro_precision": round(float(mp * 100.0), 2),
            "macro_recall": round(float(mr * 100.0), 2),
            "macro_f1": round(float(mf1 * 100.0), 2),
            "weighted_f1": round(float(wf1 * 100.0), 2),
        }

    per_class = {}
    preds_ens = p_ens.argmax(-1)
    for idx, cls_name in enumerate(ck["class_names"]):
        m_cls = (y == idx)
        if m_cls.any():
            per_class[cls_name] = {
                "total": int(m_cls.sum()),
                "correct": int((preds_ens[m_cls] == idx).sum()),
                "acc": round(float((preds_ens[m_cls] == idx).mean() * 100.0), 2),
            }

    results = {
        "dataset": "INCLUDE Extended (44 classes: Greetings, Pronouns, Seasons, Days&Time)",
        "num_classes": len(ck["class_names"]),
        "test_clips": int(len(y)),
        "models": {
            "Stream_K_838d": metrics(p_k),
            "Stream_V_VideoMAE": metrics(p_v),
            "Stream_H_DINOv2": metrics(p_h),
            "Gated_HK_Live": metrics(p_hk),
            "Gated_VK": metrics(p_vk),
            "Gated_VHK": metrics(p_vhk),
            "MultiStream_Ensemble_VHK": metrics(p_ens),
        },
        "per_class": per_class,
    }

    Path("report").mkdir(parents=True, exist_ok=True)
    with open("report/include_eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results["models"], indent=2))


if __name__ == "__main__":
    evaluate_all()

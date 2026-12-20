import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from scripts.train_unified_slt import compute_wer
from src.data.isl_text import ConceptVocab, clean_sentence_text, sentence_to_isl_concepts
from src.eval.metrics import compute_metrics
from src.features.keypoints import KeypointExtractor
from src.models.lora_utils import apply_lora_to_decoder
from src.models.sign_conformer import SignConformerEncoder
from src.models.unified_slt import UnifiedSignSLT
from src.train.train_classifier import interpolate_dropped_hands
from src.utils import get_device, load_config


def load_unified_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab = ConceptVocab.from_dict(ckpt["vocab"])
    lm_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(lm_name, local_files_only=True)
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    base_lm = AutoModelForSeq2SeqLM.from_pretrained(lm_name, dtype=amp_dtype, local_files_only=True)
    lm = apply_lora_to_decoder(base_lm, r=32, alpha=64, dropout=0.05, target_modules=["q", "k", "v", "o", "wi", "wo"])
    encoder = SignConformerEncoder(in_dim=542, d_model=384, layers=6, nhead=8, ff_dim=1024, dropout=0.15)
    model = UnifiedSignSLT(encoder=encoder, lm=lm, ctc_vocab_size=len(vocab), num_visual_tokens=32, dropout=0.15)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, tokenizer, vocab, amp_dtype


@torch.no_grad()
def eval_split(model, tokenizer, vocab, amp_dtype, df_sub: pd.DataFrame, cache_dir: str, device: torch.device, split_name: str) -> Dict[str, Any]:
    cache_p = Path(cache_dir)
    hyps, refs, pr_cs_all, gt_cs_all = [], [], [], []
    examples = []
    use_amp = torch.cuda.is_available()

    rows_valid = []
    for _, r in df_sub.iterrows():
        fp = cache_p / f"{r['clip_id']}.npy"
        if fp.exists():
            rows_valid.append((r, fp))

    bs = 8
    for i in range(0, len(rows_valid), bs):
        chunk = rows_valid[i:i + bs]
        ks = []
        txts = []
        gt_cs = []
        cids = []
        for r, fp in chunk:
            arr = np.load(fp).astype(np.float32)
            if len(arr) > 160:
                idx = np.linspace(0, len(arr) - 1, 160).astype(int)
                arr = arr[idx]
                arr[1:, 270:540] = arr[1:, :270] - arr[:-1, :270]
                arr[0, 270:540] = 0.0
            arr = interpolate_dropped_hands(arr)
            ks.append(torch.from_numpy(arr))
            txt = clean_sentence_text(str(r["text"]))
            txts.append(txt)
            gt_cs.append(str(r.get("concepts", "")).split() or sentence_to_isl_concepts(txt))
            cids.append(str(r["clip_id"]))

        t_max = max(x.size(0) for x in ks)
        k_pad = torch.zeros((len(ks), t_max, 542), dtype=torch.float32, device=device)
        mask = torch.zeros((len(ks), t_max), dtype=torch.bool, device=device)
        for bi, x in enumerate(ks):
            k_pad[bi, :x.size(0)] = x.to(device)
            mask[bi, :x.size(0)] = True

        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            texts, pr_cs, confs = model.translate(k_pad, mask, tokenizer, vocab, max_new_tokens=48, num_beams=4)

        hyps.extend(texts)
        refs.extend(txts)
        pr_cs_all.extend(pr_cs)
        gt_cs_all.extend(gt_cs)
        for cid, r_t, h_t, pc, cf in zip(cids, txts, texts, pr_cs, confs):
            if len(examples) < 12:
                examples.append({"clip_id": cid, "ref": r_t, "hyp": h_t, "ctc_concepts": pc, "conf": round(cf, 3)})

    m = compute_metrics(hyps, refs)
    wer = compute_wer(hyps, refs)
    tp = fp = fn = 0
    for pr, gt in zip(pr_cs_all, gt_cs_all):
        sp, sg = set(pr), set(gt)
        tp += len(sp & sg)
        fp += len(sp - sg)
        fn += len(sg - sp)
    c_f1 = round(100.0 * (2 * tp) / max(1, 2 * tp + fp + fn), 2)
    return {
        "split": split_name,
        "count": len(hyps),
        "wer": wer,
        "concept_f1": c_f1,
        "bleu_1": m["bleu_1"],
        "bleu_4": m["bleu_4"],
        "rouge_l": m["rouge_l"],
        "chrf": m["chrf"],
        "examples": examples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/unified_slt_best.pt")
    parser.add_argument("--manifest", default="data/manifest_v3_clean.csv")
    parser.add_argument("--cache", default="cache_v3/K")
    parser.add_argument("--out", default="report/unified_slt_eval.json")
    args = parser.parse_args()

    device = get_device()
    model, tokenizer, vocab, amp_dtype = load_unified_model(args.ckpt, device)
    manifest_p = args.manifest if Path(args.manifest).exists() else "data/manifest_v3.csv"
    df = pd.read_csv(manifest_p)

    results = {}
    for sp in ["dev", "test_unseen_signer", "test_unseen_sentences", "test_unseen_videos", "test_vocab"]:
        sub = df[df["split"] == sp].reset_index(drop=True)
        if len(sub) == 0:
            continue
        res = eval_split(model, tokenizer, vocab, amp_dtype, sub, args.cache, device, sp)
        results[sp] = res
        print(
            f"\n[{sp:22s}] n={res['count']:3d} | WER={res['wer']:5.2f}% | "
            f"Concept-F1={res['concept_f1']:5.2f}% | BLEU-1={res['bleu_1']:5.2f} | "
            f"BLEU-4={res['bleu_4']:5.2f} | ROUGE-L={res['rouge_l']:5.2f} | chrF={res['chrf']:5.2f}"
        )
        for ex in res["examples"][:5]:
            print(f"   REF: {ex['ref']}")
            print(f"   HYP: {ex['hyp']}  [CTC={ex['ctc_concepts']}]")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Eval] Saved full evaluation report -> {args.out}")


if __name__ == "__main__":
    main()

import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.utils import load_config, get_device
from src.data.collate import SignCollateFn
from src.models.sign_translator import SignTranslator
from src.models.lora_utils import apply_lora_to_decoder
from src.train.train_translate import MemoryMappedSignDataset
from src.eval.metrics import compute_metrics


def main():
    cfg = load_config("configs/include_v2.yaml")
    device = get_device()
    lm_name = cfg["model"].get("lm", "google/flan-t5-base")
    tokenizer = AutoTokenizer.from_pretrained(lm_name)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    base_lm = AutoModelForSeq2SeqLM.from_pretrained(lm_name, torch_dtype=dtype)
    lora_cfg = cfg["model"].get("lora", {})
    lm = apply_lora_to_decoder(
        base_lm,
        r=lora_cfg.get("r", 32),
        alpha=lora_cfg.get("alpha", 64),
        dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get("targets", ["q", "k", "v", "o", "wi", "wo"]),
    )
    model = SignTranslator(cfg, lm).to(device)
    ck = torch.load("checkpoints/best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"], strict=False)
    model.eval()

    df = pd.read_csv("data/manifest_continuous.csv")
    test_ids = set(json.load(open("data/splits_continuous/test.json")))
    df_test = df[df["clip_id"].isin(test_ids)].reset_index(drop=True)
    ds = MemoryMappedSignDataset(df_test, cache_dir="cache_continuous", streams=cfg["model"]["streams"], max_frames=240)
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=SignCollateFn(tokenizer=None))

    hyps, refs, samples = [], [], []
    with torch.no_grad():
        for b in loader:
            feats = {k: v.to(device) for k, v in b["feats"].items()}
            mask = b["mask"].to(device)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=dtype):
                gen_ids = model.translate(feats=feats, mask=mask, num_beams=4, max_new_tokens=64, no_repeat_ngram_size=2)
            dec = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            hyps.extend(dec)
            refs.extend(b["texts"])

    m = compute_metrics(hyps, refs)
    for i in range(min(8, len(hyps))):
        samples.append({"clip_id": df_test.iloc[i]["clip_id"], "glosses": df_test.iloc[i]["glosses"], "ref": refs[i], "hyp": hyps[i]})

    out = {"test_clips": len(hyps), **m, "samples": samples}
    Path("report").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("report/continuous_eval_results.json", "w"), indent=2)
    print("[Continuous Test Eval]", json.dumps({k: out[k] for k in ["test_clips", "bleu_1", "bleu_2", "bleu_3", "bleu_4", "chrf", "rouge_l"]}, indent=2))


if __name__ == "__main__":
    main()

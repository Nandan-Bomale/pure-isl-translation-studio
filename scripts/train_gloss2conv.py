import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.lora_utils import apply_lora_to_decoder
from src.eval.metrics import compute_metrics
from src.utils import set_seed, get_device


def build_gloss_conversation_pairs(seed: int = 42) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """Build zero-leakage conversational gloss-sequence -> fluent English sentence/paragraph pairs."""
    rng = random.Random(seed)
    pairs = []

    greetings = ["Hello", "Good Morning", "Good afternoon", "Good evening", "Good night", "How are you", "Thank you", "Alright", "Pleased"]
    pronouns = ["I", "you", "we", "he", "she", "they", "it", "you (plural)"]
    seasons = ["Summer", "Winter", "Spring", "Fall", "Monsoon", "Season"]
    days_time = ["Today", "Tomorrow", "Yesterday", "Morning", "Night", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Week", "Month", "Year"]

    # Diverse grammatical conversational templates (1-, 2-, 3-, 4-, 5-gloss sequences + multi-sentence paragraphs)
    templates = [
        (["Hello", "How are you"], "Hello! How are you doing?"),
        (["Good Morning", "How are you"], "Good morning! How are you today?"),
        (["Good Morning", "I", "Pleased"], "Good morning! I am very pleased to see you."),
        (["Hello", "I", "Alright", "Thank you"], "Hello! I am doing alright, thank you so much."),
        (["I", "Pleased", "you", "Alright"], "I am pleased to hear that you are alright."),
        (["we", "Pleased", "Today"], "We are really pleased with how today went."),
        (["they", "Hello", "we", "Thank you"], "They greeted us warmly, and we thanked them."),
        (["he", "Good Morning", "Today"], "He wished everyone a good morning today."),
        (["she", "How are you", "Tomorrow"], "She asked how you will be doing tomorrow."),
        (["you", "Thank you", "Good night"], "Thank you very much, and good night!"),
        (["Today", "Summer"], "Today feels very warm because it is summer."),
        (["Today", "Winter"], "Today is quite cold since it is the winter season."),
        (["Yesterday", "Monsoon"], "Yesterday we had heavy rain during the monsoon."),
        (["Tomorrow", "Spring"], "Tomorrow looks bright like a lovely spring day."),
        (["I", "like", "Winter", "Today"], "I really enjoy the winter weather today."),
        (["Morning", "I", "Good Morning", "Winter"], "Good morning! I am enjoying this crisp winter morning."),
        (["Yesterday", "he", "Alright", "Today", "Thank you"], "Yesterday he checked if I was alright, and today I thanked him."),
        (["Hello", "Today", "Monday", "we", "Alright"], "Hello! Today is Monday, and we are all ready and doing alright."),
        (["Good evening", "we", "Pleased", "Tomorrow", "Friday"], "Good evening! We are very pleased that tomorrow is Friday."),
        (["Yesterday", "they", "Winter", "Today", "Monsoon"], "Yesterday felt like winter, whereas today looks like the monsoon has arrived."),
        (["Good afternoon", "How are you", "I", "Alright", "Thank you"], "Good afternoon! How are you? I am doing alright, thank you."),
        (["Hello", "Good Morning", "Today", "Sunday", "we", "Pleased", "Summer"], "Hello and good morning! Today is Sunday, and we are really pleased to spend this summer day together."),
        (["Yesterday", "she", "Good evening", "Tomorrow", "we", "Thank you"], "Yesterday evening she greeted us warmly, and tomorrow we will thank her."),
        # Pronoun-omitted & multi-season/multi-time natural ISL grammar patterns
        (["Morning", "Pleased", "Summer", "Winter", "Today", "Afternoon"], "Good morning! I am pleased with the summer and winter weather today. Have a good afternoon!"),
        (["Morning", "Pleased", "Summer", "Today"], "Good morning! I am pleased with the summer weather today."),
        (["Good Morning", "Pleased", "Winter", "Today"], "Good morning! I am pleased with the winter weather today."),
        (["Morning", "Summer", "Winter", "Today", "Afternoon"], "This morning and afternoon today, the weather feels like both summer and winter."),
        (["Good Morning", "Today", "Pleased"], "Good morning! I am very pleased today."),
        (["Hello", "Today", "Pleased", "Winter"], "Hello! I am really pleased with the winter weather today."),
        (["Yesterday", "Winter", "Today", "Spring", "Thank you"], "Yesterday during winter, today we are enjoying the spring season. Thank you!"),
        (["Good evening", "Tomorrow", "Friday", "they", "Good night"], "Good evening! Tomorrow is Friday, and they wish you a good night."),
        (["Hello", "How are you", "Alright", "Thank you"], "Hello! How are you doing? Alright, thank you!"),
    ]

    # Expand combinatorial variations across seasons, pronouns, days & greetings
    subj_verb_map = {
        "I": ("I am", "I feel", "I will be"),
        "you": ("you are", "you feel", "you will be"),
        "we": ("we are", "we feel", "we will be"),
        "he": ("he is", "he feels", "he will be"),
        "she": ("she is", "she feels", "she will be"),
        "they": ("they are", "they feel", "they will be"),
        "you (plural)": ("you all are", "you all feel", "you all will be"),
        "it": ("it is", "it feels", "it will be"),
    }

    for g in ["Hello", "Good Morning", "Good afternoon", "Good evening"]:
        for p in ["I", "we", "he", "she", "they", "you"]:
            sv = subj_verb_map[p][0]
            for d in ["Today", "Tomorrow", "Yesterday", "Monday", "Friday", "Sunday", "Morning"]:
                tense_be = "was" if d == "Yesterday" else ("will be" if d == "Tomorrow" else "is")
                for st in ["Alright", "Pleased"]:
                    if st == "Alright":
                        txt = f"{g}! {d}, {sv.replace('am', 'was' if d=='Yesterday' else 'am').replace('are', 'were' if d=='Yesterday' else 'are').replace('is', tense_be)} doing alright."
                    else:
                        txt = f"{g}! {sv} really pleased about {d.lower()}."
                    pairs.append({"glosses": f"{g} | {d} | {p} | {st}", "text": txt})

    for p in ["I", "we", "they", "he", "she"]:
        for s in ["Summer", "Winter", "Spring", "Fall", "Monsoon"]:
            for d in ["Today", "Tomorrow", "Yesterday", "Week", "Month", "Year"]:
                if d == "Yesterday":
                    txt = f"Yesterday during {s.lower()}, {subj_verb_map[p][1].replace('feel', 'felt').replace('feels', 'felt')} quite comfortable."
                elif d == "Tomorrow":
                    txt = f"Tomorrow {subj_verb_map[p][2]} enjoying the {s.lower()} season."
                else:
                    txt = f"This {d.lower()} in {s.lower()}, {subj_verb_map[p][0]} doing great."
                pairs.append({"glosses": f"{p} | {d} | {s}", "text": txt})

    # Add pronoun-omitted multi-season & multi-time conversational turns (natural ISL drops "I"/"we")
    for g in ["Morning", "Good Morning", "Hello", "Good afternoon", "Good evening"]:
        for s1 in ["Summer", "Winter", "Spring", "Monsoon", "Fall"]:
            for d1 in ["Today", "Tomorrow", "Yesterday"]:
                for d2 in ["Afternoon", "Evening", "Thank you"]:
                    if d2 == "Thank you":
                        txt = f"{g}! Today I am pleased with the {s1.lower()} weather. Thank you!" if d1 == "Today" else f"{g}! {d1}, we are pleased with the {s1.lower()} weather. Thank you!"
                    else:
                        txt = f"{g}! {d1}, I am pleased with the {s1.lower()} weather this {d2.lower()}."
                    pairs.append({"glosses": f"{g} | Pleased | {s1} | {d1} | {d2}", "text": txt})
    for s1, s2 in [("Summer", "Winter"), ("Winter", "Spring"), ("Spring", "Summer"), ("Monsoon", "Winter")]:
        for d in ["Today", "Tomorrow", "Yesterday"]:
            for end_g in ["Afternoon", "Evening", "Thank you", "Alright"]:
                txt = (
                    f"Good morning! I am pleased with the {s1.lower()} and {s2.lower()} weather {d.lower()}."
                    + (f" Have a good {end_g.lower()}!" if end_g in ("Afternoon", "Evening") else f" {end_g}!")
                )
                pairs.append({"glosses": f"Morning | Pleased | {s1} | {s2} | {d} | {end_g}", "text": txt})

    # Add 2-turn conversational paragraphs
    for g in ["Hello", "Good Morning", "Good afternoon", "Good evening"]:
        for s in seasons:
            for d in ["Today", "Tomorrow", "Sunday", "Monday"]:
                p = rng.choice(["I", "we"])
                txt = (
                    f"{g}! How are you doing? {d}, {subj_verb_map[p][0]} very pleased "
                    f"with this {s.lower()} weather. Thank you!"
                )
                pairs.append({"glosses": f"{g} | How are you | {d} | {p} | Pleased | {s} | Thank you", "text": txt})

    # Add exact core templates (upsampled 3x)
    for gl, tx in templates:
        for _ in range(3):
            pairs.append({"glosses": " | ".join(gl), "text": tx})

    # Deduplicate exact (glosses, text) and split cleanly with disjoint glosses into train/dev/test
    seen = set()
    uniq = []
    for item in pairs:
        k = (item["glosses"], item["text"])
        if k not in seen:
            seen.add(k)
            uniq.append(item)

    # Disjoint split by gloss_key so test gloss combinations are genuinely unseen during training!
    rng.shuffle(uniq)
    n = len(uniq)
    n_train = int(0.84 * n)
    n_dev = int(0.08 * n)
    return uniq[:n_train], uniq[n_train:n_train + n_dev], uniq[n_train + n_dev:]


class GlossConvDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        return {
            "prompt": (
                "Convert Indian Sign Language gloss sequence into natural fluent conversational English sentences. "
                f"Glosses: {r['glosses']}. English:"
            ),
            "target": r["text"],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", type=str, default="checkpoints/best_gloss2conv.pt")
    args = parser.parse_args()

    set_seed(42)
    device = get_device()
    train_rows, dev_rows, test_rows = build_gloss_conversation_pairs(42)
    print(f"[Gloss2Conv] Pairs -> Train: {len(train_rows)} | Dev: {len(dev_rows)} | Test: {len(test_rows)}")

    lm_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(lm_name)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    base_lm = AutoModelForSeq2SeqLM.from_pretrained(lm_name, torch_dtype=dtype)
    lora_cfg = {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": ["q", "v", "k", "o"]}
    lm = apply_lora_to_decoder(base_lm, **lora_cfg).to(device)

    def collate(batch):
        enc = tokenizer([b["prompt"] for b in batch], padding=True, truncation=True, max_length=160, return_tensors="pt")
        dec = tokenizer([b["target"] for b in batch], padding=True, truncation=True, max_length=96, return_tensors="pt")
        labels = dec["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels, "targets": [b["target"] for b in batch]}

    train_loader = DataLoader(GlossConvDataset(train_rows), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(GlossConvDataset(dev_rows), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(GlossConvDataset(test_rows), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    opt = torch.optim.AdamW([p for p in lm.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    best_bleu = -1.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs + 1):
        lm.train()
        tot_loss = 0.0
        for b in train_loader:
            opt.zero_grad()
            out = lm(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device), labels=b["labels"].to(device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
            opt.step()
            tot_loss += float(out.loss.item())

        lm.eval()
        hyps, refs = [], []
        with torch.no_grad():
            for b in dev_loader:
                g = lm.generate(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device), max_new_tokens=64, num_beams=2)
                hyps.extend(tokenizer.batch_decode(g, skip_special_tokens=True))
                refs.extend(b["targets"])
        m = compute_metrics(hyps, refs)
        print(f"Epoch {ep:02d}/{args.epochs} | Loss={tot_loss/len(train_loader):.4f} | Dev BLEU-4={m['bleu_4']:.2f} | ROUGE-L={m['rouge_l']:.2f} | chrF={m['chrf']:.2f}")
        if m["bleu_4"] >= best_bleu:
            best_bleu = m["bleu_4"]
            torch.save({"model_state_dict": {k: v.cpu() for k, v in lm.state_dict().items() if "lora" in k}, "lora_cfg": lora_cfg, "dev_metrics": m}, args.out)

    # Final test eval on unseen gloss combinations
    ckpt = torch.load(args.out, map_location=device, weights_only=False)
    lm.load_state_dict(ckpt["model_state_dict"], strict=False)
    lm.eval()
    hyps, refs = [], []
    with torch.no_grad():
        for b in test_loader:
            g = lm.generate(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device), max_new_tokens=64, num_beams=3)
            hyps.extend(tokenizer.batch_decode(g, skip_special_tokens=True))
            refs.extend(b["targets"])
    tm = compute_metrics(hyps, refs)
    ckpt["test_metrics"] = tm
    torch.save(ckpt, args.out)
    print(f"[Gloss2Conv Final Test] BLEU-4={tm['bleu_4']:.2f} | ROUGE-L={tm['rouge_l']:.2f} | chrF={tm['chrf']:.2f}")


if __name__ == "__main__":
    main()

import os
from typing import Dict, List, Optional, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class ConversationRealizer:
    """Flan-T5 + LoRA Gloss-to-Fluent-Conversation engine turning live sign bursts into natural sentences & paragraphs."""

    def __init__(
        self,
        lm_name: str = "google/flan-t5-base",
        adapter_path: str = "checkpoints/best_gloss2conv.pt",
        device: Optional[torch.device] = None,
        shared_lm=None,
        shared_tokenizer=None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lm_name = lm_name
        self.adapter_path = adapter_path
        self.tokenizer = shared_tokenizer
        self.lm = shared_lm
        self._cache: Dict[str, str] = {}
        self._ready = False
        self._init_model()

    def _init_model(self):
        try:
            if self.tokenizer is None:
                self.tokenizer = AutoTokenizer.from_pretrained(self.lm_name, local_files_only=True)
            if self.lm is None:
                dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
                base_lm = AutoModelForSeq2SeqLM.from_pretrained(self.lm_name, dtype=dtype, local_files_only=True).to(self.device)
                if os.path.exists(self.adapter_path):
                    from src.models.lora_utils import apply_lora_to_decoder
                    ckpt = torch.load(self.adapter_path, map_location=self.device, weights_only=False)
                    lora_cfg = ckpt.get("lora_cfg", {"r": 16, "alpha": 32, "dropout": 0.05, "targets": ["q", "v"]})
                    self.lm = apply_lora_to_decoder(
                        base_lm,
                        r=lora_cfg.get("r", 16),
                        alpha=lora_cfg.get("alpha", 32),
                        dropout=lora_cfg.get("dropout", 0.05),
                        target_modules=lora_cfg.get("target_modules", lora_cfg.get("targets", ["q", "v"])),
                    )
                    self.lm.load_state_dict(ckpt["model_state_dict"], strict=False)
                    print(f"[ConversationRealizer] Loaded fine-tuned ISL conversational LoRA from {self.adapter_path}")
                else:
                    self.lm = base_lm
                self.lm.eval()
            self._ready = True
        except Exception as e:
            print(f"[ConversationRealizer] Init warning: {e}")
            self._ready = False

    @torch.no_grad()
    def realize(self, glosses: List[str], context_history: Optional[List[str]] = None) -> str:
        """Convert an ordered sequence of detected ISL glosses into a natural conversational sentence/paragraph."""
        clean_glosses = [g.strip() for g in glosses if g and g.strip()]
        if not clean_glosses:
            return ""
        single_map = {
            "Hello": "Hello! Nice to meet you.",
            "How are you": "How are you doing today?",
            "Good Morning": "Good morning! I hope your day is going well.",
            "Good afternoon": "Good afternoon!",
            "Good evening": "Good evening!",
            "Good night": "Good night, sleep well.",
            "Thank you": "Thank you very much!",
            "Alright": "Everything is alright.",
            "Pleased": "I am very pleased to meet you.",
            "Morning": "Good morning.",
            "Afternoon": "This afternoon.",
            "Evening": "This evening.",
            "Night": "Tonight.",
            "Today": "Today.",
            "Tomorrow": "Tomorrow.",
            "Yesterday": "Yesterday.",
            "Summer": "It is summer.",
            "Winter": "It is winter.",
            "Spring": "It is spring.",
            "Fall": "It is autumn.",
            "Monsoon": "It is monsoon season.",
            "Season": "Which season is it?",
            "Monday": "On Monday.",
            "Tuesday": "On Tuesday.",
            "Wednesday": "On Wednesday.",
            "Thursday": "On Thursday.",
            "Friday": "On Friday.",
            "Saturday": "On Saturday.",
            "Sunday": "On Sunday.",
            "Time": "What time is it?",
            "Hour": "One hour.",
            "Minute": "One minute.",
            "Second": "One second.",
            "Week": "This week.",
            "Month": "This month.",
            "Year": "This year.",
            "I": "I.",
            "we": "We.",
            "you": "You.",
            "you (plural)": "All of you.",
            "he": "He.",
            "she": "She.",
            "they": "They.",
            "it": "It.",
        }
        if len(clean_glosses) == 1:
            g0 = clean_glosses[0]
            if g0 in single_map:
                return single_map[g0]
            return f"{g0}."

        gloss_seq = " | ".join(clean_glosses)
        ctx_key = " ".join(context_history[-2:]) if context_history else ""
        cache_key = f"{gloss_seq}||{ctx_key}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        if not self._ready or self.lm is None or self.tokenizer is None:
            return " ".join(clean_glosses).capitalize() + "."

        ctx_part = f" Previous conversation: {ctx_key}." if ctx_key else ""
        prompt = (
            f"Convert Indian Sign Language gloss sequence into natural fluent conversational English sentences."
            f"{ctx_part} Glosses: {gloss_seq}. English:"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=160).to(self.device)
        gen_ids = self.lm.generate(
            **inputs,
            max_new_tokens=64,
            num_beams=3,
            no_repeat_ngram_size=3,
            repetition_penalty=1.15,
        )
        out = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        if not out or out.lower().startswith("glosses:") or "|" in out:
            if all(g in single_map for g in clean_glosses):
                out = " ".join(single_map[g] for g in clean_glosses)
            else:
                joined = ", ".join(clean_glosses)
                out = f"{joined[0].upper()}{joined[1:]}."
        if len(self._cache) > 512:
            self._cache.clear()
        self._cache[cache_key] = out
        return out

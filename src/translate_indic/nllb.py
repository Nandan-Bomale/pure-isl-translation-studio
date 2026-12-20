from typing import Dict, List, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class NLLBMulitlingualTranslator:
    """Translate English text to Hindi and Kannada using facebook/nllb-200-distilled-600M."""
    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M", device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        # Language codes for NLLB-200
        self.lang_codes = {
            "english": "eng_Latn",
            "hindi": "hin_Deva",
            "kannada": "kan_Knda"
        }

    def _init_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def translate(self, text: str, target_lang: str = "hindi") -> str:
        if self.model is None:
            self._init_model()

        tgt_code = self.lang_codes.get(target_lang.lower())
        if tgt_code is None:
            raise ValueError(f"Target language '{target_lang}' not supported. Supported: {list(self.lang_codes.keys())}")

        self.tokenizer.src_lang = self.lang_codes["english"]
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        
        forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(tgt_code)
        generated_tokens = self.model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_new_tokens=100
        )
        translated = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        return translated

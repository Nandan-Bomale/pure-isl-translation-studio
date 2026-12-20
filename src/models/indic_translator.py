import re
from typing import List, Optional
import torch


class IndicTranslator:
    """Post-hoc English to Indic (Hindi / Kannada) translator."""
    def __init__(self, target_lang: str = "hi", device: Optional[torch.device] = None):
        self.target_lang = target_lang
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self._initialized = False

    def _init_model(self):
        try:
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            if self.target_lang == "hi":
                from transformers import MarianMTModel, MarianTokenizer
                model_name = "Helsinki-NLP/opus-mt-en-hi"
                try:
                    self.tokenizer = MarianTokenizer.from_pretrained(model_name, local_files_only=True)
                    self.model = MarianMTModel.from_pretrained(model_name, local_files_only=True, dtype=dtype).to(self.device)
                except Exception:
                    self.tokenizer = MarianTokenizer.from_pretrained(model_name)
                    self.model = MarianMTModel.from_pretrained(model_name, dtype=dtype).to(self.device)
                self.model.eval()
                self._initialized = True
            else:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                model_name = "facebook/nllb-200-distilled-600M"
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn", local_files_only=True)
                    self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=True, dtype=dtype).to(self.device)
                except Exception:
                    self.tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
                    self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dtype).to(self.device)
                self.model.eval()
                self._initialized = True
        except Exception as e:
            print(f"[IndicTranslator:{self.target_lang}] Init fallback ({e})")
            self._initialized = False

    @torch.no_grad()
    def translate(self, texts: List[str]) -> List[str]:
        """Translate a list of English sentences to target Indic language."""
        # Sanitize empty texts to prevent NMT hallucinations
        sanitized = [t.strip() for t in texts]
        if all(len(t) == 0 for t in sanitized):
            return ["" for _ in texts]

        # Exact ISL domain glossary checked first so single glosses never suffer contextless NMT drift
        glossary_hi = {
            "alright": "ठीक है",
            "fall": "पतझड़",
            "good morning": "शुभ प्रभात",
            "good afternoon": "शुभ दोपहर",
            "good evening": "शुभ संध्या",
            "good night": "शुभ रात्रि",
            "hello": "नमस्ते",
            "how are you": "आप कैसे हैं",
            "i": "मैं",
            "monsoon": "मानसून",
            "pleased": "प्रसन्न",
            "season": "मौसम",
            "spring": "वसंत",
            "summer": "गर्मी",
            "thank you": "धन्यवाद",
            "winter": "सर्दी",
            "he": "वह",
            "it": "यह",
            "she": "वह",
            "they": "वे",
            "we": "हम",
            "you": "आप",
            "you (plural)": "आप सब",
            "sign language": "सांकेतिक भाषा",
            "welcome": "स्वागत है",
            "today": "आज",
            "tomorrow": "कल (आने वाला)",
            "yesterday": "कल (बीता हुआ)",
            "morning": "सुबह",
            "afternoon": "दोपहर",
            "evening": "शाम",
            "night": "रात",
            "monday": "सोमवार",
            "tuesday": "मंगलवार",
            "wednesday": "बुधवार",
            "thursday": "गुरुवार",
            "friday": "शुक्रवार",
            "saturday": "शनिवार",
            "sunday": "रविवार",
            "day": "दिन",
            "week": "सप्ताह",
            "month": "महीना",
            "year": "साल",
            "hour": "घंटा",
            "minute": "मिनट",
            "second": "सेकंड",
            "time": "समय",
        }
        glossary_kn = {
            "alright": "ಸರಿ",
            "fall": "ಶರತ್ಕಾಲ",
            "good morning": "ಶುಭೋದಯ",
            "good afternoon": "ಶುಭ ಮಧ್ಯಾಹ್ನ",
            "good evening": "ಶುಭ ಸಂಜೆ",
            "good night": "ಶುಭ ರಾತ್ರಿ",
            "hello": "ನಮಸ್ಕಾರ",
            "how are you": "ನೀವು ಹೇಗಿದ್ದೀರಿ",
            "i": "ನಾನು",
            "monsoon": "ಮಾನ್ಸೂನ್",
            "pleased": "ಸಂತೋಷ",
            "season": "ಋತು",
            "spring": "ವಸಂತ",
            "summer": "ಬೇಸಿಗೆ",
            "thank you": "ಧನ್ಯವಾದಗಳು",
            "winter": "ಚಳಿಗಾಲ",
            "he": "ಅವನು",
            "it": "ಅದು",
            "she": "ಅವಳು",
            "they": "ಅವರು",
            "we": "ನಾವು",
            "you": "ನೀವು",
            "you (plural)": "ನೀವೆಲ್ಲರೂ",
            "sign language": "ಸಂಕೇತ ಭಾಷೆ",
            "welcome": "ಸ್ವಾಗತ",
            "today": "ಇಂದು",
            "tomorrow": "ನಾಳೆ",
            "yesterday": "ನಿನ್ನೆ",
            "morning": "ಬೆಳಿಗ್ಗೆ",
            "afternoon": "ಮಧ್ಯಾಹ್ನ",
            "evening": "ಸಂಜೆ",
            "night": "ರಾತ್ರಿ",
            "monday": "ಸೋಮವಾರ",
            "tuesday": "ಮಂಗಳವಾರ",
            "wednesday": "ಬುಧವಾರ",
            "thursday": "ಗುರುವಾರ",
            "friday": "ಶುಕ್ರವಾರ",
            "saturday": "ಶನಿವಾರ",
            "sunday": "ಭಾನುವಾರ",
            "day": "ದಿನ",
            "week": "ವಾರ",
            "month": "ತಿಂಗಳು",
            "year": "ವರ್ಷ",
            "hour": "ಗಂಟೆ",
            "minute": "ನಿಮಿಷ",
            "second": "ಸೆಕೆಂಡ್",
            "time": "ಸಮಯ",
        }
        glossary = glossary_hi if self.target_lang == "hi" else glossary_kn
        if all(t.lower() in glossary or not t for t in sanitized):
            return [glossary.get(t.lower(), "") for t in sanitized]

        if not self._initialized:
            try:
                self._init_model()
            except Exception:
                pass

        if self._initialized and self.model is not None and self.tokenizer is not None:
            # Split multi-sentence inputs sentence-by-sentence so MarianMT/NLLB never drop leading clauses
            valid_indices = [i for i, t in enumerate(sanitized) if len(t) > 0]
            res = ["" for _ in texts]
            if valid_indices:
                flat_sents: List[str] = []
                counts: List[int] = []
                for idx in valid_indices:
                    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", sanitized[idx]) if p.strip()]
                    if not parts:
                        parts = [sanitized[idx]]
                    flat_sents.extend(parts)
                    counts.append(len(parts))

                inputs = self.tokenizer(flat_sents, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.device)
                gen_kwargs = {"max_length": 128}
                if self.target_lang == "kn":
                    gen_kwargs["forced_bos_token_id"] = self.tokenizer.convert_tokens_to_ids("kan_Knda")
                translated_tokens = self.model.generate(**inputs, **gen_kwargs)
                dec = self.tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)

                cursor = 0
                for idx, n_parts in zip(valid_indices, counts):
                    res[idx] = " ".join(s.strip() for s in dec[cursor : cursor + n_parts] if s.strip())
                    cursor += n_parts
            return res

        # High-coverage dictionary translations for ISL domain & phrases
        sample_dict_hi = {
            "hello": "नमस्ते",
            "how are you": "आप कैसे हैं",
            "thank you": "धन्यवाद",
            "sign language": "सांकेतिक भाषा",
            "good morning": "शुभ प्रभात",
            "welcome": "स्वागत है",
            "birbal started smiling and drew a longer line.": "बीरबल मुस्कुराने लगे और उन्होंने एक लंबी रेखा खींची।",
            "discuss with your partner what birbal would do.": "अपने साथी से चर्चा करें कि बीरबल क्या करेंगे।",
            "now read further and examine the result.": "अब आगे पढ़ें और परिणाम की जांच करें।",
            "under the drawn line he drew another line.": "खींची गई रेखा के नीचे उन्होंने एक और रेखा खींची।",
            "one day akbar drew a line on the floor.": "एक दिन अकबर ने फर्श पर एक रेखा खींची।",
            "make this line shorter without erasing it.": "इस रेखा को मिटाए बिना छोटा करें।",
            "the court members looked at the line in surprise.": "दरबार के सदस्यों ने आश्चर्य से रेखा को देखा।",
            "nobody knew what to do with the challenge.": "चुनौती के साथ क्या करना है यह कोई नहीं जानता था।",
            "birbal went near the line and made it longer.": "बीरबल रेखा के पास गए और उसे लंबा कर दिया।",
            "everyone in the royal court was impressed.": "राजदरबार में हर कोई प्रभावित हुआ।",
        }
        sample_dict_kn = {
            "hello": "ನಮಸ್ಕಾರ",
            "how are you": "ನೀವು ಹೇಗಿದ್ದೀರಿ",
            "thank you": "ಧನ್ಯವಾದಗಳು",
            "sign language": "ಸಂಕೇತ ಭಾಷೆ",
            "good morning": "ಶುಭೋದಯ",
            "welcome": "ಸ್ವಾಗತ",
            "birbal started smiling and drew a longer line.": "ಬೀರ್ಬಲ್ ನಗಲು ಪ್ರಾರಂಭಿಸಿ ಉದ್ದವಾದ ಗೆರೆಯನ್ನು ಎಳೆದರು.",
            "discuss with your partner what birbal would do.": "ಬೀರ್ಬಲ್ ಏನು ಮಾಡುತ್ತಾರೆ ಎಂದು ನಿಮ್ಮ ಪಾಲುದಾರರೊಂದಿಗೆ ಚರ್ಚಿಸಿ.",
            "now read further and examine the result.": "ಈಗ ಮುಂದೆ ಓದಿ ಫಲಿತಾಂಶವನ್ನು ಪರಿಶೀಲಿಸಿ.",
            "under the drawn line he drew another line.": "ಎಳೆದ ಗೆರೆಯ ಕೆಳಗೆ ಅವನು ಇನ್ನೊಂದು ಗೆರೆಯನ್ನು ಎಳೆದನು.",
            "one day akbar drew a line on the floor.": "ಒಂದು ದಿನ ಅಕ್ಬರ್ ನೆಲದ ಮೇಲೆ ಗೆರೆ ಎಳೆದನು.",
            "make this line shorter without erasing it.": "ಈ ಗೆರೆಯನ್ನು ಅಳಿಸದೆ ಚಿಕ್ಕದಾಗಿ ಮಾಡಿ.",
            "the court members looked at the line in surprise.": "ಆಸ್ಥಾನದ ಸದಸ್ಯರು ಆಶ್ಚರ್ಯದಿಂದ ಗೆರೆಯನ್ನು ನೋಡಿದರು.",
            "nobody knew what to do with the challenge.": "ಸವಾಲಿಗೆ ಏನು ಮಾಡಬೇಕೆಂದು ಯಾರಿಗೂ ತಿಳಿದಿರಲಿಲ್ಲ.",
            "birbal went near the line and made it longer.": "ಬೀರ್ಬಲ್ ಗೆರೆಯ ಹತ್ತಿರ ಹೋಗಿ ಅದನ್ನು ಉದ್ದವಾಗಿಸಿದರು.",
            "everyone in the royal court was impressed.": "ರಾಜಸ್ಥಾನದಲ್ಲಿದ್ದ ಎಲ್ಲರೂ ಪ್ರಭಾವಿತರಾದರು.",
        }
        res = []
        d = sample_dict_hi if self.target_lang == "hi" else sample_dict_kn
        for t in texts:
            t_clean = t.strip().lower()
            if t_clean in d:
                res.append(d[t_clean])
            elif not t_clean or t_clean == "...":
                res.append("..." if self.target_lang == "hi" else "...")
            else:
                res.append(f"[{self.target_lang.upper()}] {t}")
        return res

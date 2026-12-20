import re
import unicodedata
from typing import Optional


def normalize_text(text: str) -> str:
    """Normalize subtitle text: Unicode NFKC, remove artifacts, clean whitespace."""
    if not isinstance(text, str):
        return ""
    
    # Unicode NFKC normalization
    text = unicodedata.normalize("NFKC", text)
    
    # Remove HTML entities and tags
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&[a-z]+;", " ", text)
    
    # Remove common subtitle artifact annotations: e.g. [Music], (Applause), [Laughter]
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"\([^\)]*\)", " ", text)
    
    # Remove speaker tags like "Speaker 1:", "Interviewer:"
    text = re.sub(r"^[A-Za-z0-9\s]+:\s*", "", text)
    
    # Collapse consecutive whitespace and strip
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_valid_sample(
    text: str,
    duration: float,
    min_dur_s: float = 1.0,
    max_dur_s: float = 30.0,
    min_words: int = 3,
    max_words: int = 60
) -> bool:
    """Validate sample duration and text length."""
    if not (min_dur_s <= duration <= max_dur_s):
        return False
    words = text.split()
    if len(words) < min_words or len(words) > max_words:
        return False
    return True

import re
from typing import Dict, List

# English function words not manually signed in standard ISL (retained only when standalone or WH/pronoun/negation)
ISL_STOPWORDS = {
    "a", "an", "the", "am", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "at", "by", "for", "with", "from", "as", "into",
    "and", "or", "but", "so", "that", "this", "these", "those", "there", "here",
    "very", "quite", "really", "just", "only", "about", "than", "then", "also",
    "does", "did", "would", "should", "could", "might", "may", "shall", "will",
    "its", "it's", "i'm", "you're", "we're", "they're", "he's", "she's", "let's",
    "lets", "uh", "um",
}

LEMMA_MAP: Dict[str, str] = {
    "cooks": "cook", "cooking": "cook", "cooked": "cook",
    "drinks": "drink", "drinking": "drink", "drank": "drink",
    "eats": "eat", "eating": "eat", "ate": "eat", "eaten": "eat",
    "goes": "go", "going": "go", "went": "go", "gone": "go",
    "comes": "come", "coming": "come", "came": "come",
    "works": "work", "working": "work", "worked": "work",
    "walks": "walk", "walking": "walk", "walked": "walk",
    "writes": "write", "writing": "write", "wrote": "write", "written": "write",
    "reads": "read", "reading": "read",
    "studies": "study", "studying": "study", "studied": "study",
    "helps": "help", "helping": "help", "helped": "help",
    "needs": "need", "needing": "need", "needed": "need",
    "wants": "want", "wanting": "want", "wanted": "want",
    "likes": "like", "liking": "like", "liked": "like",
    "loves": "love", "loving": "love", "loved": "love",
    "learns": "learn", "learning": "learn", "learned": "learn",
    "sits": "sit", "sitting": "sit", "sat": "sit",
    "sleeps": "sleep", "sleeping": "sleep", "slept": "sleep",
    "crying": "cry", "cries": "cry", "cried": "cry",
    "feeling": "feel", "feels": "feel", "felt": "feel",
    "doing": "do", "done": "do",
    "taking": "take", "takes": "take", "took": "take", "taken": "take",
    "giving": "give", "gives": "give", "gave": "give", "given": "give",
    "telling": "tell", "tells": "tell", "told": "tell",
    "asking": "ask", "asks": "ask", "asked": "ask",
    "making": "make", "makes": "make", "made": "make",
    "talking": "talk", "talks": "talk", "talked": "talk",
    "looking": "look", "looks": "look", "looked": "look",
    "trying": "try", "tries": "try", "tried": "try",
    "chatting": "chat", "chatted": "chat",
    "enjoyed": "enjoy", "enjoying": "enjoy", "enjoys": "enjoy",
    "hurt": "hurt", "hurting": "hurt", "hurts": "hurt",
    "hiding": "hide", "hidden": "hide",
    "stopped": "stop", "stopping": "stop",
    "suffering": "suffer", "suffers": "suffer", "suffered": "suffer",
    "completed": "complete", "completing": "complete",
    "divides": "divide", "dividing": "divide", "divided": "divide",
    "produces": "produce", "producing": "produce", "produced": "produce",
    "parents": "parent", "teachers": "teacher", "students": "student",
    "friends": "friend", "days": "day", "weeks": "week", "months": "month",
    "years": "year", "hours": "hour", "minutes": "minute", "seconds": "second",
    "things": "thing", "questions": "question", "answers": "answer",
    "schools": "school", "colleges": "college", "hospitals": "hospital",
    "doctors": "doctor", "trains": "train", "buses": "bus", "cells": "cell",
    "organisms": "organism", "plants": "plant", "animals": "animal",
    "don't": "not", "do not": "not", "can't": "cannot", "cannot": "cannot",
    "won't": "not", "didn't": "not", "isn't": "not", "aren't": "not",
    "collegeschool": "college",
    "alright": "alright", "pleased": "please", "thank you": "thank",
}


def clean_sentence_text(raw: str) -> str:
    """Normalize OCR/Whisper sentence text into clean grammatical English."""
    s = str(raw or "").strip()
    s = re.sub(r"^(Teacher|Student|Doctor|Patient|Mother|Daughter|Interviewer|Person\s*\d*)\s*:\s*", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    # Clean stray OCR punctuation artifacts
    s = re.sub(r"^[^\w]+", "", s)
    s = s.replace(" | ", " ").strip()
    return s


def lemmatize_token(tok: str) -> str:
    t = tok.lower().strip(".,!?;:\"'()[]{}")
    if not t:
        return ""
    if t in LEMMA_MAP:
        return LEMMA_MAP[t]
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("ing") and t not in {"morning", "evening", "spring", "hearing", "thing", "something", "nothing"}:
        stem = t[:-3]
        if len(stem) >= 3:
            return stem
    if len(t) > 4 and t.endswith("ed") and t not in {"pleased", "bored", "tired"}:
        stem = t[:-2]
        if len(stem) >= 3:
            return stem
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def sentence_to_isl_concepts(text: str, max_concepts: int = 16) -> List[str]:
    """Extract ordered content concepts corresponding to signed ISL gloss tokens."""
    cleaned = clean_sentence_text(text).lower()
    # Expand common multi-word contractions cleanly before tokenizing
    cleaned = re.sub(r"\b(don't|doesn't|didn't)\b", "not", cleaned)
    cleaned = re.sub(r"\b(can't|couldn't)\b", "cannot", cleaned)
    cleaned = re.sub(r"\b(won't|wouldn't|isn't|aren't|wasn't|weren't)\b", "not", cleaned)
    cleaned = re.sub(r"\bthank\s+you\b", "thank", cleaned)

    raw_tokens = re.findall(r"[a-z]+", cleaned)
    concepts: List[str] = []
    for raw_t in raw_tokens:
        if raw_t in ISL_STOPWORDS:
            continue
        lem = lemmatize_token(raw_t)
        if not lem or lem in ISL_STOPWORDS:
            continue
        if not concepts or concepts[-1] != lem:
            concepts.append(lem)
        if len(concepts) >= max_concepts:
            break

    # Fallback if sentence contained only stopwords (e.g., "It is there.")
    if not concepts and raw_tokens:
        for raw_t in raw_tokens[:4]:
            lem = lemmatize_token(raw_t) or raw_t
            if lem:
                concepts.append(lem)
    return concepts


class ConceptVocab:
    """CTC concept vocabulary with index 0 reserved strictly for CTC <blank>."""

    def __init__(self, tokens: List[str]):
        uniq = []
        seen = {"<blank>", "<unk>"}
        for t in tokens:
            t_c = t.strip().lower()
            if t_c and t_c not in seen:
                seen.add(t_c)
                uniq.append(t_c)
        self.id_to_token: List[str] = ["<blank>", "<unk>"] + uniq
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.id_to_token)}
        self.blank_id = 0
        self.unk_id = 1

    def __len__(self) -> int:
        return len(self.id_to_token)

    def encode_concepts(self, concepts: List[str]) -> List[int]:
        return [self.token_to_id.get(c, self.unk_id) for c in concepts if c]

    def encode_text(self, text: str) -> List[int]:
        return self.encode_concepts(sentence_to_isl_concepts(text))

    def ctc_greedy_decode(self, pred_ids: List[int]) -> List[str]:
        out: List[str] = []
        prev = -1
        for pid in pred_ids:
            if pid != prev and pid != self.blank_id:
                tok = self.id_to_token[pid] if 0 <= pid < len(self.id_to_token) else ""
                if tok and tok != "<unk>":
                    out.append(tok)
            prev = pid
        return out

    def to_dict(self) -> Dict[str, List[str]]:
        return {"id_to_token": self.id_to_token}

    @classmethod
    def from_dict(cls, data: Dict[str, List[str]]) -> "ConceptVocab":
        tokens = [t for t in data["id_to_token"] if t not in ("<blank>", "<unk>")]
        return cls(tokens)

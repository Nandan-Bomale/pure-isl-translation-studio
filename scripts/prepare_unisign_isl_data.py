import os
import re
from pathlib import Path
import pandas as pd


OCR_FIXES = {
    "witl": "with",
    "Thanl": "Thank",
    "th road": "the road",
    "on y ": "on your ",
    "of y ": "of your ",
    "get we soon": "get well soon",
    "Cricle": "Circle",
    "Brinijal": "Brinjal",
    "0ctcber": "October",
    "Septembel": "September",
    "Novembel": "November",
    "Decembel": "December",
    "ldli": "Idli",
    "Itakecoldwaterin": "I take cold water in",
    "canbeeaten": "can be eaten",
    "isfar": "is far from",
    "ison": "is on",
    "meyourblack": "me your black",
    "Usethewhitecolourchalk": "Use the white colour chalk",
    "theblackboard": "the blackboard",
    "wewilllearna newlesson todayentitled": "we will learn a new lesson today entitled",
    "headach": "headache",
    "Studyin": "Studying",
    "Sund": "Sunday",
    "Wednesda": "Wednesday",
    "wint": "winter",
    "celeb on": "celebrated on",
    "0'clocl": "o'clock",
    "O'clo": "o'clock",
    "Ganesh Chaturth": "Ganesh Chaturthi",
    "Raksha Bandha": "Raksha Bandhan",
    "Independence Da": "Independence Day",
    "Blood pressur": "Blood pressure",
    "Good to see you aga": "Good to see you again",
    "Please give me your": "Please give me your",
    "I am sorry for this mist": "I am sorry for this mistake",
    "They have a headachee": "They have a headache",
}

ISLRTC_DROP_EXACT = {
    "Greetings and s:",
    "Introducing work, p",
    "Expressing feeling ar",
    "People and Relations",
    "Daily routine",
    "Describing cC size o",
    "Sha",
    "Calend",
    "Sentences",
    "Makin sentence",
    "Verb",
    "Noun anc",
    "Pooy",
    "Gramm Subjec",
    "Fruits",
    "100 School related terms",
    "Health a dis",
    "L1.2:Job",
    "7.3: Means of",
    "Famous plac",
    "Choeketai",
    "Wea",
    "Actior",
    "SEA",
    "Simple neg",
    "Manners and",
}


def clean_islrtc_caption(raw: str) -> str:
    s = str(raw).strip()
    if not s or s in ISLRTC_DROP_EXACT:
        return ""
    if "aJTU" in s or "061360" in s or "8 2 R 5" in s:
        return ""
    if re.match(r"^(L\d|Set \d|\d+\.)", s):
        return ""

    # Strip CJK / stray leading OCR tokens
    s = re.sub(r"[^\x00-\x7F]+", " ", s)
    s = re.sub(r"^(aaaSaas|SSS|ERASER|SCHOOL|D|O)\s+", "", s)
    s = re.sub(r"^(Ans:\s*Well/Fine or\s*|For example:\s*|Students:\s*)", "", s)
    if s.startswith("SCHOOL "):
        s = s[len("SCHOOL "):]

    for bad, good in OCR_FIXES.items():
        s = s.replace(bad, good)

    # Expand slash alternatives like "Eat/Food" -> "Eat or Food" or clean single word
    if "/" in s and len(s.split()) <= 3:
        s = s.replace("/", " / ")
    if " or Congratulations!" in s:
        s = "I congratulate you!"

    s = re.sub(r"\s+", " ", s).strip()
    if len(s) < 2 or s.endswith(":"):
        return ""
    return s


def main() -> None:
    rows = []

    # 1. manifest_v3_clean.csv (cache_v3/K)
    df_v3 = pd.read_csv("data/manifest_v3_clean.csv")
    dropped_yt = 0
    for _, r in df_v3.iterrows():
        cid = str(r["clip_id"])
        npy_path = Path("cache_v3/K") / f"{cid}.npy"
        if not npy_path.exists():
            continue
        src = str(r["source"])
        txt = str(r["text"]).strip()
        if src == "islrtc_yt_train":
            txt = clean_islrtc_caption(txt)
            if not txt:
                dropped_yt += 1
                continue
        elif src == "islrtc_yt_dev":
            if txt in ISLRTC_DROP_EXACT or txt.startswith("1.Seek") or txt.startswith("6. Use"):
                continue

        # Normalize capitalization/punctuation cleanly for generative mT5
        if txt == "I":
            txt_clean = "I"
        elif len(txt) > 0:
            txt_clean = txt[0].upper() + txt[1:]
        else:
            continue

        rows.append({
            "clip_id": cid,
            "cache_path": str(npy_path).replace("\\", "/"),
            "text": txt_clean,
            "source": src,
            "split": str(r["split"]),
            "n_frames": int(r["n_frames"]),
            "is_sentence": int(len(txt_clean.split()) >= 2),
        })

    # 2. manifest_continuous.csv (cache_continuous/K) — multi-sign continuous sentences
    df_cont = pd.read_csv("data/manifest_continuous.csv")
    for _, r in df_cont.iterrows():
        cid = str(r["clip_id"])
        npy_path = Path("cache_continuous/K") / f"{cid}.npy"
        if not npy_path.exists():
            continue
        sp = str(r["split"])
        mapped_split = "test_continuous" if sp == "test" else sp
        txt = str(r["text"]).strip()
        rows.append({
            "clip_id": cid,
            "cache_path": str(npy_path).replace("\\", "/"),
            "text": txt,
            "source": "continuous_isl",
            "split": mapped_split,
            "n_frames": 75,
            "is_sentence": 1,
        })

    out_df = pd.DataFrame(rows)
    out_path = "data/manifest_unisign_isl.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path}: total={len(out_df)}, dropped noisy yt={dropped_yt}")
    print("\nBreakdown by split:")
    print(out_df["split"].value_counts().to_string())
    print("\nBreakdown by source:")
    print(out_df["source"].value_counts().to_string())


if __name__ == "__main__":
    main()

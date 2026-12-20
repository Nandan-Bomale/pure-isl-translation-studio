"""Prepare clean ISLVT + held-out iSign continuous ISL test clips & manifest with zero leakage."""

import hashlib
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


# Clean typo/grammar normalization for ISLVT Excel labels (matches Kaggle training script)
ISLVT_CLEAN_TEXT: Dict[int, str] = {
    1: "Hello, how are you?",
    2: "Welcome home.",
    3: "The family is big.",
    4: "Mother cooks food.",
    5: "The boy is short.",
    6: "The girl is hungry.",
    7: "The marriage is today.",
    8: "Aunty is watering plants.",
    9: "Uncle gets fruits.",
    10: "Grandfather is sick.",
    11: "Grandmother is going to the market.",
    12: "Grandmother will go to the market.",
    13: "Grandmother had gone to the market.",
    14: "The baby is cute.",
    15: "The couple just separated.",
    16: "They were granted divorce.",
    17: "Which places can we go to see?",
    18: "I came home very late.",
    19: "This is not my work.",
    20: "I will let you know in a day.",
    21: "We are going out at night.",
    22: "This week we are having a holiday.",
    23: "Christmas is a month of celebration.",
    24: "This is not a leap year.",
    25: "Raju came before Tanu.",
    26: "I will eat after him.",
    28: "Finish your work.",
    29: "The temperature near the furnace is hot.",
    30: "It is very hot here.",
    31: "Food is tasty.",
    32: "It is cold coffee.",
    33: "It is cold in Pune.",
    34: "Pizza is not healthy food.",
    35: "Milk is good for health.",
    36: "Children like to drink milk.",
    37: "Coffee is hot.",
    38: "Curd is sweet.",
    39: "Eggs are white.",
    40: "My bag is blue in colour.",
    41: "The dress is green.",
    43: "Black eyes.",
    44: "I love black coffee.",
    45: "She has no money.",
    46: "Apples are nutritious.",
    47: "Cheese toppings are good.",
    48: "He drinks too much.",
    49: "She lives life like a queen.",
    50: "I eat fruits with a fork.",
    51: "The cup is white in colour.",
    52: "Cereals have protein.",
    53: "Water is cold.",
    54: "Cookies are stale.",
    55: "Cookies are fresh.",
    56: "Clothes are old.",
    57: "The shirt is white.",
    58: "Pants are old.",
    59: "Socks are torn.",
    60: "Shoes are dirty.",
    61: "Health is important.",
    62: "Wash your hands.",
    63: "I have to give her ten rupees.",
    64: "Dollars are American currency.",
    65: "There are too many coins.",
    66: "What is the cost of tickets?",
    67: "I have five paisa.",
    68: "There are many animals in the zoo.",
    69: "A cat is a pet animal.",
    70: "A dog is a pet animal.",
    71: "Birds fly in the sky.",
    72: "I go to the bathroom.",
    73: "I brush my teeth.",
    74: "She broke her teeth.",
    75: "Sleep well.",
    76: "He will comb his hair.",
    77: "There is sunlight in the room.",
    79: "Clean your teeth.",
    80: "Clean the floor.",
    81: "This is a wooden comb.",
}

# Exact held-out sentence IDs where take-2 is strictly kept out of training
TEST_ISLVT_NUMS = {1, 10, 11, 14, 18, 21, 31, 32, 35, 44, 50, 61, 62, 71, 76}
DEV_ISLVT_NUMS = {3, 6, 12, 20, 28, 34, 40, 57, 68, 80}


def parse_islvt_excel(xlsx_path: Path) -> Dict[int, Tuple[str, str]]:
    with zipfile.ZipFile(xlsx_path) as z:
        shared: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            r_xml = ET.fromstring(z.read("xl/sharedStrings.xml"))
            ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            for si in r_xml.findall("s:si", ns):
                shared.append("".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
        sheet_xml = [n for n in z.namelist() if n.startswith("xl/worksheets/sheet")][0]
        sroot = ET.fromstring(z.read(sheet_xml))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        out: Dict[int, Tuple[str, str]] = {}
        for row in sroot.findall(".//s:row", ns):
            vals = []
            for c in row.findall("s:c", ns):
                t = c.attrib.get("t")
                v = c.find("s:v", ns)
                if v is None:
                    isel = c.find("s:is", ns)
                    vals.append("".join(x.text or "" for x in isel.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")) if isel is not None else "")
                elif t == "s":
                    vals.append(shared[int(v.text)])
                else:
                    vals.append(v.text)
            if vals and vals[0].isdigit():
                out[int(vals[0])] = (vals[1].strip(), vals[3].strip() if len(vals) >= 4 else "")
        return out


def pick_secondary_take(files: List[Path]) -> Tuple[Path, List[Path]]:
    """Deterministically pick take-2 / _1 for held-out test/dev and keep primary take for train."""
    scored = []
    for p in files:
        n = p.name.lower()
        is_sec = 1 if ("(2)" in n or " 2." in n or "_1." in n) else 0
        scored.append((is_sec, p.name, p))
    scored.sort(key=lambda x: (x[0], x[1]))
    primary = [x[2] for x in scored[:-1]]
    heldout = scored[-1][2]
    return heldout, primary


def main() -> None:
    raw_dir = Path("data/islvt_raw/Indian Sign Language Video and Text dataset for sentences (ISLVT)")
    eval_dir = Path("data/continuous_eval_clips")
    eval_dir.mkdir(parents=True, exist_ok=True)

    excel_map = parse_islvt_excel(raw_dir / "marathi-English_ISLgloss1.xlsx")
    seen_hashes = set()
    by_num: Dict[int, List[Path]] = {}
    for p in sorted(raw_dir.glob("*.mp4")):
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        m = re.match(r"^(\d+)\s+(.+)$", p.stem)
        if m:
            by_num.setdefault(int(m.group(1)), []).append(p)

    rows = []
    benchmarks = []

    for num in sorted(by_num.keys()):
        files = by_num[num]
        en_clean = ISLVT_CLEAN_TEXT.get(num) or excel_map.get(num, ("", ""))[0]
        gloss_raw = excel_map.get(num, ("", ""))[1]
        if num in TEST_ISLVT_NUMS and len(files) >= 2:
            held, train_files = pick_secondary_take(files)
            for tf in train_files:
                rows.append({"clip_id": f"islvt_{num:02d}_tr_{tf.stem}", "video_path": str(tf), "text": en_clean, "gloss": gloss_raw, "split": "train", "sent_num": num})
            dst = eval_dir / f"islvt_{num:02d}_test.mp4"
            shutil.copy2(held, dst)
            rows.append({"clip_id": f"islvt_{num:02d}_test", "video_path": str(dst), "text": en_clean, "gloss": gloss_raw, "split": "test", "sent_num": num})
            benchmarks.append({
                "id": f"islvt_{num:02d}",
                "dataset": "ISLVT (Unseen Take)",
                "label": f"ISLVT #{num}: {en_clean}",
                "name": dst.name,
                "video": str(dst).replace("\\", "/"),
                "gold_text": en_clean,
                "gloss": gloss_raw,
                "sign_mode": "isl",
            })
        elif num in DEV_ISLVT_NUMS and len(files) >= 2:
            held, train_files = pick_secondary_take(files)
            for tf in train_files:
                rows.append({"clip_id": f"islvt_{num:02d}_tr_{tf.stem}", "video_path": str(tf), "text": en_clean, "gloss": gloss_raw, "split": "train", "sent_num": num})
            rows.append({"clip_id": f"islvt_{num:02d}_dev", "video_path": str(held), "text": en_clean, "gloss": gloss_raw, "split": "dev", "sent_num": num})
        else:
            for idx_f, tf in enumerate(files):
                rows.append({"clip_id": f"islvt_{num:02d}_{idx_f}", "video_path": str(tf), "text": en_clean, "gloss": gloss_raw, "split": "train", "sent_num": num})

    df_out = pd.DataFrame(rows)
    df_out.to_csv("data/islvt_manifest.csv", index=False)
    print(f"Saved data/islvt_manifest.csv ({len(df_out)} unique clips):", df_out["split"].value_counts().to_dict())

    # Download 5 clean held-out iSign Stage 2 test.csv clips into data/continuous_eval_clips
    isign_picks = [
        ("779bb3acf518-30", "Five fingers on my left."),
        ("43a0131cb836-3", "Read and act out this story."),
        ("vbuEvtq_3Fg--4", "This is so that the child grows up healthy."),
        ("mb920DFo394_e2", "Water is essential for/to living things."),
        ("CO-cLZl36nI--33", "The poet had no other way."),
    ]
    for uid, gold in isign_picks:
        dst = eval_dir / f"isign_{uid}.mp4"
        if not dst.exists():
            cmd = ["kaggle", "datasets", "download", "-d", "inferno12123/isign-stage2-20k", "-f", f"videos/{uid}.mp4", "-p", str(eval_dir), "--unzip"]
            subprocess.run(cmd, capture_output=True, text=True)
            dl_mp4 = eval_dir / f"{uid}.mp4"
            dl_nested = eval_dir / "videos" / f"{uid}.mp4"
            dl_zip = eval_dir / f"{uid}.mp4.zip"
            if dl_nested.exists():
                shutil.move(str(dl_nested), str(dst))
            elif dl_mp4.exists():
                shutil.move(str(dl_mp4), str(dst))
            if dl_zip.exists():
                dl_zip.unlink()
        if dst.exists():
            benchmarks.append({
                "id": f"isign_{uid}",
                "dataset": "iSign Stage-2 (Test)",
                "label": f"iSign Test: {gold}",
                "name": dst.name,
                "video": str(dst).replace("\\", "/"),
                "gold_text": gold,
                "gloss": "",
                "sign_mode": "isl",
            })
        else:
            print(f"[Warn] Could not fetch iSign clip {uid}")

    # Clean up empty videos subdir if created by kaggle --unzip
    vid_sub = eval_dir / "videos"
    if vid_sub.exists() and not any(vid_sub.iterdir()):
        vid_sub.rmdir()

    bm_path = eval_dir / "benchmarks.json"
    bm_path.write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")
    print(f"Saved {len(benchmarks)} continuous evaluation benchmarks -> {bm_path}")


if __name__ == "__main__":
    main()

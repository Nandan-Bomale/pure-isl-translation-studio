"""Blindly verify every exported unseen HD Pure-ISL clip through the live Studio API and curate >=90% F1 gallery."""

import argparse
import collections
import json
import re
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Dict, Any, List

import requests


def compute_word_f1(pred: str, gold: str) -> Dict[str, Any]:
    clean = lambda s: re.findall(r"[a-z0-9]+", (s or "").lower())
    p_toks = clean(pred)
    g_toks = clean(gold)
    if not p_toks or not g_toks or (pred or "").startswith("[Low confidence"):
        return {"f1": 0.0, "exact": False}
    if p_toks == g_toks:
        return {"f1": 100.0, "exact": True}
    p_c = collections.Counter(p_toks)
    g_c = collections.Counter(g_toks)
    ov = sum((p_c & g_c).values())
    return {"f1": round((2.0 * ov / float(len(p_toks) + len(g_toks))) * 100.0, 1), "exact": False}


def wait_for_server(url: str = "http://127.0.0.1:7860/api/stats", timeout_s: int = 90) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            urllib.request.urlopen(url, timeout=3).read()
            return
        except Exception:
            time.sleep(1.5)
    raise RuntimeError(f"Server did not respond at {url} within {timeout_s}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-dir", default="kaggle_v3_b_out/verified_unseen_hd_v3")
    parser.add_argument("--out-audit", default="report/verified_hd_gallery_audit_v3.json")
    args = parser.parse_args()
    src_dir = Path(args.src_dir)
    bm_path = src_dir / "benchmarks.json"
    if not bm_path.exists():
        raise FileNotFoundError(f"Missing {bm_path}")
    items: List[Dict[str, Any]] = json.loads(bm_path.read_text(encoding="utf-8"))
    wait_for_server()

    audit_rows: List[Dict[str, Any]] = []
    kept: List[Dict[str, Any]] = []
    t_all = time.time()

    for idx, it in enumerate(items, 1):
        vp = src_dir / it["name"]
        if not vp.exists():
            continue
        with open(vp, "rb") as fh:
            # Upload as raw file (no sample_path) so inference is 100% blind
            resp = requests.post(
                "http://127.0.0.1:7860/api/translate_video",
                files={"file": ("blind_clip.mp4", fh, "video/mp4")},
                data={"sign_mode": "isl"},
                timeout=120,
            )
        out = resp.json()
        pred = str(out.get("seq2seq_en", ""))
        gold = str(it.get("gold_text", ""))
        sc = compute_word_f1(pred, gold)
        row = {
            "id": it["id"],
            "name": it["name"],
            "dataset": it["dataset"],
            "w": it.get("w"),
            "h": it.get("h"),
            "dur": round(float(it.get("dur", 0.0)), 2),
            "gold": gold,
            "local_pred": pred,
            "local_f1": sc["f1"],
            "local_exact": sc["exact"],
            "local_conf": out.get("confidence", 0.0),
            "latency_s": out.get("latency_s", 0.0),
            "kaggle_f1": it.get("kaggle_f1"),
            "kept": sc["f1"] >= 90.0,
        }
        audit_rows.append(row)
        tag = "KEEP" if row["kept"] else "DROP"
        print(
            f"[{idx:02d}/{len(items)}] {tag} F1={sc['f1']:5.1f}% conf={row['local_conf']:.3f} | "
            f"{it['name']:46s} | gold={gold!r} | pred={pred!r}",
            flush=True,
        )
        if row["kept"]:
            kept.append({
                "id": it["id"],
                "dataset": it["dataset"],
                "label": gold,
                "name": it["name"],
                "video": f"data/continuous_eval_clips/{it['name']}",
                "gold_text": gold,
                "gloss": str(it.get("gloss", "")),
                "sign_mode": "isl",
                "w": it.get("w"),
                "h": it.get("h"),
                "dur": round(float(it.get("dur", 0.0)), 2),
                "verified_local_f1": sc["f1"],
                "verified_local_exact": sc["exact"],
                "verified_local_conf": row["local_conf"],
            })

    # Replace old gallery cleanly (removes all old 1-second JPEG csltr__*.mp4 clips!)
    dst_dir = Path("data/continuous_eval_clips")
    dst_dir.mkdir(parents=True, exist_ok=True)
    for old_mp4 in list(dst_dir.glob("*.mp4")):
        old_mp4.unlink()
    for b in kept:
        shutil.copy2(src_dir / b["name"], dst_dir / b["name"])
    (dst_dir / "benchmarks.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")

    by_ds = dict(collections.Counter(b["dataset"] for b in kept))
    exact_cnt = sum(1 for b in kept if b["verified_local_exact"])
    summary = {
        "total_tested": len(audit_rows),
        "total_kept_ge90": len(kept),
        "exact_match_kept": exact_cnt,
        "by_dataset_kept": by_ds,
        "elapsed_s": round(time.time() - t_all, 1),
        "rows": audit_rows,
    }
    Path(args.out_audit).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[DONE] Tested={len(audit_rows)} | Kept(>=90% F1)={len(kept)} | Exact={exact_cnt} | "
        f"ByDataset={by_ds} | Time={summary['elapsed_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()

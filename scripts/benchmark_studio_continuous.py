"""Blind end-to-end benchmark of StudioEngine across continuous ISL, ASL, and OOD video suites."""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import sacrebleu
from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.web_app import StudioEngine, _collect_benchmarks, _compute_text_match


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark StudioEngine on all local continuous & demo clips.")
    parser.add_argument("--coco-min-conf", type=float, default=None, help="Override StudioEngine.coco_min_conf")
    parser.add_argument("--dual-min-conf", type=float, default=None, help="Override StudioEngine.dual_min_conf")
    parser.add_argument("--limit", type=int, default=0, help="Optional max clips per dataset for quick probe")
    parser.add_argument("--out", type=str, default="report/studio_continuous_benchmark.json")
    args = parser.parse_args()

    eng = StudioEngine(config_path="configs/include_v2.yaml", checkpoint_path="checkpoints/best_include_cls.pt")
    if args.coco_min_conf is not None:
        eng.coco_min_conf = args.coco_min_conf
    if args.dual_min_conf is not None:
        eng.dual_min_conf = args.dual_min_conf

    print(
        f"[Bench] unisign={eng.unisign_model is not None} | coco133={eng._isl_uses_coco133} | "
        f"coco_min_conf={eng.coco_min_conf} | dual_min_conf={eng.dual_min_conf}"
    )

    benchmarks = _collect_benchmarks()
    if args.limit and args.limit > 0:
        grouped_tmp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for b in benchmarks:
            if len(grouped_tmp[b["dataset"]]) < args.limit:
                grouped_tmp[b["dataset"]].append(b)
        benchmarks = [item for lst in grouped_tmp.values() for item in lst]

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    results: List[Dict[str, Any]] = []
    by_dataset: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    t_all = time.time()
    for idx, bm in enumerate(benchmarks, 1):
        vp = bm["path"]
        mode = bm.get("sign_mode", "isl")
        gold = bm.get("gold_text", "")
        out = eng.process_video_file(vp, orig_filename=bm["name"], sign_mode=mode)
        pred = out.get("seq2seq_en", "")
        conf = float(out.get("confidence", 0.0) or 0.0)
        match = _compute_text_match(pred, gold) if gold else {"match_pct": None, "exact_match": None}
        rl = round(scorer.score(gold, pred)["rougeL"].fmeasure * 100.0, 2) if (gold and not pred.startswith("[Low")) else 0.0

        row = {
            "id": bm.get("id", bm["name"]),
            "dataset": bm["dataset"],
            "name": bm["name"],
            "sign_mode": mode,
            "model_mode": out.get("model_mode", ""),
            "confidence": conf,
            "latency_s": out.get("latency_s", 0.0),
            "gold_text": gold,
            "pred_text": pred,
            "match_pct": match["match_pct"],
            "exact_match": match["exact_match"],
            "rouge_l": rl,
        }
        results.append(row)
        by_dataset[bm["dataset"]].append(row)
        tag = f"EM={match['exact_match']} F1={match['match_pct']}" if gold else "NO_GOLD"
        print(
            f"[{idx:02d}/{len(benchmarks)}] [{bm['dataset']}] {bm['name']} | conf={conf:.2f} | {tag}\n"
            f"   GOLD: {gold}\n   PRED: {pred}",
            flush=True,
        )

    summary: Dict[str, Any] = {}
    print("\n================ DATASET SUMMARY ================", flush=True)
    for ds_name, rows in by_dataset.items():
        with_gold = [r for r in rows if r["gold_text"]]
        avg_conf = round(float(np.mean([r["confidence"] for r in rows])), 4)
        avg_lat = round(float(np.mean([r["latency_s"] for r in rows])), 2)
        ds_info: Dict[str, Any] = {
            "count": len(rows),
            "avg_confidence": avg_conf,
            "avg_latency_s": avg_lat,
        }
        if with_gold:
            refs = [r["gold_text"] for r in with_gold]
            hyps = [r["pred_text"] for r in with_gold]
            b4 = round(float(sacrebleu.corpus_bleu(hyps, [refs]).score), 2)
            rl_m = round(float(np.mean([r["rouge_l"] for r in with_gold])), 2)
            f1_m = round(float(np.mean([r["match_pct"] for r in with_gold])), 2)
            em_m = round(float(np.mean([100.0 if r["exact_match"] else 0.0 for r in with_gold])), 2)
            ds_info.update({"exact_match_pct": em_m, "word_f1_pct": f1_m, "rouge_l": rl_m, "bleu_4": b4})
        summary[ds_name] = ds_info
        print(f" - {ds_name}: {ds_info}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "total_elapsed_s": round(time.time() - t_all, 2),
                "coco133": eng._isl_uses_coco133,
                "coco_min_conf": eng.coco_min_conf,
                "dual_min_conf": eng.dual_min_conf,
                "summary": summary,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()

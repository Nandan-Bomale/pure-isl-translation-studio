"""End-to-End Live Continuous WebSocket Benchmark (20+ unseen HD continuous ISL videos across all 3 corpora).

Streams un-mirrored 512px JPEG (q=0.90) frames directly through ws://127.0.0.1:7860/ws/live
in default `continuous` mode, matching the exact browser WebSocket protocol in src/web/index.html.
Reports live FPS, tracking latency, pose/hand/face lock, Exact Match, Word F1, BLEU-4, and ROUGE-L.
"""

import asyncio
import collections
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import websockets


def word_f1(pred: str, gold: str) -> Tuple[float, bool]:
    clean = lambda s: re.findall(r"[a-z0-9]+", (s or "").lower())
    p_toks, g_toks = clean(pred), clean(gold)
    if not p_toks or not g_toks or (pred or "").startswith("[Low confidence"):
        return 0.0, False
    if p_toks == g_toks:
        return 100.0, True
    ov = sum((collections.Counter(p_toks) & collections.Counter(g_toks)).values())
    return round((2.0 * ov / float(len(p_toks) + len(g_toks))) * 100.0, 1), False


async def stream_clip(ws_url: str, video_path: str, mode: str = "continuous", auto_commit: int = 0, max_frames: int = 240, max_dim: int = 512, jpeg_q: int = 90) -> Dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened() and len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if max(h, w) > max_dim:
            sc = max_dim / float(max(h, w))
            f = cv2.resize(f, (max(2, int(round(w * sc)) // 2 * 2), max(2, int(round(h * sc)) // 2 * 2)))
        ok_j, buf = cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
        if ok_j:
            frames.append(bytes([auto_commit]) + buf.tobytes())
    cap.release()
    if not frames:
        return {}

    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"action": "set_mode", "sign_mode": mode}))
        await ws.recv()

        lats, fps_vals = [], []
        hands_hits = pose_hits = face_hits = 0
        last_msg: Dict[str, Any] = {}
        t0 = time.perf_counter()
        for b in frames:
            await ws.send(b)
            resp = json.loads(await ws.recv())
            lats.append(float(resp.get("latency_ms", 0.0)))
            fps_vals.append(float(resp.get("fps", 0.0)))
            if int(resp.get("hands_count", 0)) > 0:
                hands_hits += 1
            if resp.get("plm"):
                pose_hits += 1
            if resp.get("flm"):
                face_hits += 1
            last_msg = resp

        # Wait if background translation already started
        t_wait = time.perf_counter()
        while last_msg.get("translating") and (time.perf_counter() - t_wait) < 25.0:
            await asyncio.sleep(0.15)
            await ws.send(frames[-1])
            last_msg = json.loads(await ws.recv())
        # Trigger manual commit (Spacebar) if nothing committed yet
        if not last_msg.get("current_sentence") and not last_msg.get("paragraph"):
            await ws.send(json.dumps({"action": "commit"}))
            last_msg = json.loads(await ws.recv())
            t_wait2 = time.perf_counter()
            while last_msg.get("translating") and (time.perf_counter() - t_wait2) < 25.0:
                await asyncio.sleep(0.15)
                await ws.send(frames[-1])
                last_msg = json.loads(await ws.recv())

        dt_total = time.perf_counter() - t0
        return {
            "video": Path(video_path).name,
            "mode": mode,
            "frames": len(frames),
            "avg_lat_ms": round(float(np.mean(lats)), 1),
            "steady_lat_ms": round(float(np.mean(lats[3:])) if len(lats) > 3 else float(np.mean(lats)), 1),
            "avg_ws_fps": round(float(np.mean(fps_vals[3:])) if len(fps_vals) > 3 else float(np.mean(fps_vals)), 1),
            "wall_fps": round(len(frames) / max(dt_total, 1e-3), 1),
            "hand_lock_pct": round(100.0 * hands_hits / len(frames), 1),
            "pose_lock_pct": round(100.0 * pose_hits / len(frames), 1),
            "face_lock_pct": round(100.0 * face_hits / len(frames), 1),
            "label": last_msg.get("live_label", ""),
            "sentence": last_msg.get("current_sentence", "") or last_msg.get("paragraph", ""),
        }


def pick_balanced_clips(bm_path: Path, n_total: int = 24) -> List[Dict[str, Any]]:
    items = json.loads(bm_path.read_text(encoding="utf-8"))
    by_ds: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        if Path(it["video"]).exists():
            by_ds[it["dataset"]].append(it)
    # Round-robin across ALL 3 corpora so every dataset (esp. ISLVT!) is well represented
    selected: List[Dict[str, Any]] = []
    keys = sorted(by_ds.keys())
    max_per_ds = max(1, (n_total + len(keys) - 1) // max(1, len(keys)))
    for k in keys:
        selected.extend(by_ds[k][:max_per_ds])
    if len(selected) < n_total:
        used = {x["name"] for x in selected}
        for k in keys:
            for it in by_ds[k]:
                if it["name"] not in used and len(selected) < n_total:
                    selected.append(it)
                    used.add(it["name"])
    return selected[:n_total]


async def main() -> None:
    import sacrebleu
    from rouge_score import rouge_scorer
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    ws_url = "ws://127.0.0.1:7860/ws/live"
    bm_path = Path("data/continuous_eval_clips/benchmarks.json")
    picks = pick_balanced_clips(bm_path, n_total=24)
    print(f"=== Live WS Continuous Benchmark ({len(picks)} unseen HD clips, 512px q=0.90) ===", flush=True)

    rows = []
    for i, it in enumerate(picks, 1):
        res = await stream_clip(ws_url, it["video"], mode="continuous", auto_commit=0, max_frames=240)
        if not res:
            continue
        f1_v, em_v = word_f1(res["sentence"], it["gold_text"])
        res["dataset"] = it["dataset"]
        res["gold"] = it["gold_text"]
        res["word_f1"] = f1_v
        res["exact"] = em_v
        rows.append(res)
        tag = "EXACT" if em_v else f"{f1_v:5.1f}%"
        print(
            f"  [{i:02d}/{len(picks)}] {tag:6s} | {res['avg_ws_fps']:4.1f} FPS ({res['steady_lat_ms']:4.1f}ms) "
            f"| H={res['hand_lock_pct']:5.1f}% P={res['pose_lock_pct']:5.1f}% | {res['video'][:36]:36s} | pred={res['sentence']!r}",
            flush=True,
        )

    hyps = [r["sentence"] for r in rows]
    refs = [r["gold"] for r in rows]
    summary = {
        "n_clips": len(rows),
        "mode": "continuous",
        "capture": "512px JPEG q=0.90, 1:1 RGB buffer, training stride rule",
        "mean_ws_fps": round(float(np.mean([r["avg_ws_fps"] for r in rows])), 2),
        "mean_steady_lat_ms": round(float(np.mean([r["steady_lat_ms"] for r in rows])), 2),
        "mean_hand_lock_pct": round(float(np.mean([r["hand_lock_pct"] for r in rows])), 2),
        "mean_pose_lock_pct": round(float(np.mean([r["pose_lock_pct"] for r in rows])), 2),
        "exact_match_pct": round(100.0 * float(np.mean([1.0 if r["exact"] else 0.0 for r in rows])), 2),
        "mean_word_f1": round(float(np.mean([r["word_f1"] for r in rows])), 2),
        "bleu_4": round(float(sacrebleu.corpus_bleu(hyps, [refs]).score), 2),
        "chrf": round(float(sacrebleu.corpus_chrf(hyps, [refs]).score), 2),
        "rouge_l": round(float(np.mean([rs.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)])) * 100.0, 2),
        "by_dataset": {},
        "clips": rows,
    }
    by_ds = collections.defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)
    for ds, sub in by_ds.items():
        summary["by_dataset"][ds] = {
            "n": len(sub),
            "exact_match_pct": round(100.0 * float(np.mean([1.0 if r["exact"] else 0.0 for r in sub])), 2),
            "mean_word_f1": round(float(np.mean([r["word_f1"] for r in sub])), 2),
            "mean_ws_fps": round(float(np.mean([r["avg_ws_fps"] for r in sub])), 2),
        }

    Path("report/live_ws_verify_v3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SUMMARY] n={summary['n_clips']} EM={summary['exact_match_pct']}% F1={summary['mean_word_f1']}% B4={summary['bleu_4']} RL={summary['rouge_l']} | FPS={summary['mean_ws_fps']} ({summary['mean_steady_lat_ms']}ms) | Pose={summary['mean_pose_lock_pct']}% Hand={summary['mean_hand_lock_pct']}%")


if __name__ == "__main__":
    asyncio.run(main())

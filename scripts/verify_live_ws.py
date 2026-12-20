"""Real end-to-end live WebSocket benchmark: streams un-mirrored real video frames through ws://127.0.0.1:7860/ws/live."""

import asyncio
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import websockets


async def stream_clip(ws_url: str, video_path: str, mode: str, auto_commit: int = 1, max_frames: int = 120):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while cap.isOpened() and len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if w > 448:
            nh = max(2, int(round(h * 448.0 / w)))
            f = cv2.resize(f, (448, nh))
        ok_j, buf = cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        if ok_j:
            frames.append(bytes([auto_commit]) + buf.tobytes())
    cap.release()
    if not frames:
        return None

    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws:
        await ws.send(json.dumps({"action": "set_mode", "sign_mode": mode}))
        await ws.recv()

        lats, fps_vals = [], []
        hands_hits = 0
        pose_hits = 0
        face_hits = 0
        last_msg = {}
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

        # Wait briefly if background translation is running
        t_wait = time.perf_counter()
        while last_msg.get("translating") and (time.perf_counter() - t_wait) < 15.0:
            await asyncio.sleep(0.15)
            await ws.send(frames[-1])
            last_msg = json.loads(await ws.recv())
        # Trigger manual commit if nothing committed yet (like pressing Space after finishing a sign)
        if not last_msg.get("current_sentence") and not last_msg.get("gloss_timeline"):
            await ws.send(json.dumps({"action": "commit"}))
            last_msg = json.loads(await ws.recv())
            t_wait2 = time.perf_counter()
            while last_msg.get("translating") and (time.perf_counter() - t_wait2) < 15.0:
                await asyncio.sleep(0.15)
                await ws.send(frames[-1])
                last_msg = json.loads(await ws.recv())

        dt_total = time.perf_counter() - t0
        return {
            "video": Path(video_path).name,
            "mode": mode,
            "frames": len(frames),
            "avg_lat_ms": round(float(np.mean(lats)), 1),
            "avg_ws_fps": round(float(np.mean(fps_vals[3:])) if len(fps_vals) > 3 else float(np.mean(fps_vals)), 1),
            "wall_fps": round(len(frames) / max(dt_total, 1e-3), 1),
            "hand_lock_pct": round(100.0 * hands_hits / len(frames), 1),
            "pose_lock_pct": round(100.0 * pose_hits / len(frames), 1),
            "face_lock_pct": round(100.0 * face_hits / len(frames), 1),
            "label": last_msg.get("live_label", ""),
            "sentence": last_msg.get("current_sentence", "") or last_msg.get("paragraph", ""),
            "glosses": last_msg.get("gloss_timeline", []),
        }


async def main():
    ws_url = "ws://127.0.0.1:7860/ws/live"
    results = []

    # 1. Test Fast Pure-ISL Signs mode on 5 unseen INCLUDE-44 test clips
    inc_csv = Path("data/manifest_include.csv")
    if inc_csv.exists():
        df = pd.read_csv(inc_csv)
        test_df = df[df["split"] == "test"]
        seen_lbls = set()
        picks = []
        for _, r in test_df.iterrows():
            lbl = str(r.get("raw_label", "")).split(". ")[-1]
            vp = str(r["video_path"])
            if lbl not in seen_lbls and Path(vp).exists():
                seen_lbls.add(lbl)
                picks.append((lbl, vp))
            if len(picks) >= 10:
                break
        print("=== Live WS Test: fast_signs (INCLUDE-44 Unseen Test) ===", flush=True)
        for lbl, vp in picks:
            res = await stream_clip(ws_url, vp, mode="fast_signs", auto_commit=0, max_frames=160)
            if res:
                res["gold"] = lbl
                results.append(res)
                print(
                    f"  {res['video']:14s} | gold={lbl:14s} | {res['avg_ws_fps']:4.1f} FPS ({res['avg_lat_ms']:4.1f}ms) "
                    f"| hand={res['hand_lock_pct']:5.1f}% pose={res['pose_lock_pct']:5.1f}% | label={res['label']} | sent={res['sentence']!r}",
                    flush=True,
                )

    # 2. Test Continuous Pure-ISL mode on unseen HD clips across all 3 datasets (ISLVT + CSLTR-HD + ISL-HD)
    islvt_picks = [
        ("I love black coffee.", "data/continuous_eval_clips/islvt_44_test.mp4"),
        ("Wash your hands.", "data/continuous_eval_clips/islvt_62_test.mp4"),
        ("Pour some more water into the glass", "data/continuous_eval_clips/csltrhd__pour_some_more_water_into_the_glass__06.mp4"),
        ("Are you Free Today", "data/continuous_eval_clips/bis__are_you_free_today__046.mp4"),
    ]
    print("\n=== Live WS Test: continuous (3-Dataset Unseen HD, Non-Blocking BG Worker) ===", flush=True)
    for gold, vp in islvt_picks:
        if Path(vp).exists():
            res = await stream_clip(ws_url, vp, mode="continuous", auto_commit=0, max_frames=240)
            if res:
                res["gold"] = gold
                results.append(res)
                print(
                    f"  {res['video']:16s} | gold={gold:22s} | {res['avg_ws_fps']:4.1f} FPS ({res['avg_lat_ms']:4.1f}ms) "
                    f"| hand={res['hand_lock_pct']:5.1f}% pose={res['pose_lock_pct']:5.1f}% | sent={res['sentence']!r}",
                    flush=True,
                )

    Path("report/live_ws_verify.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n[Saved] report/live_ws_verify.json")


if __name__ == "__main__":
    asyncio.run(main())

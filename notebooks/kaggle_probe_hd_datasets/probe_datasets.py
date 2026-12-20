import json
import os
from collections import Counter
from pathlib import Path

import cv2


def inspect_video(p: Path):
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return None
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    dur = nf / fps if fps > 0 else 0.0
    return {"nf": nf, "fps": round(fps, 1), "w": w, "h": h, "dur": round(dur, 2)}


def main():
    inp = Path("/kaggle/input")
    print("Top-level /kaggle/input:", [str(p) for p in sorted(inp.iterdir())])
    for root in sorted(inp.rglob("*")):
        if root.is_dir() and len(root.relative_to(inp).parts) <= 4:
            mp4s = list(root.glob("*.mp4")) + list(root.glob("*.MP4")) + list(root.glob("*.avi")) + list(root.glob("*.MOV"))
            if mp4s:
                print(f"DIR({len(mp4s)} vids): {root}")

    report = {}
    # Find all video folders grouped by dataset parent
    for top in sorted(inp.iterdir()):
        if not top.is_dir():
            continue
        subs = [top] if any(p.is_dir() for p in top.iterdir()) else []
        # Walk up to find all videos
        vids = sorted([p for p in top.rglob("*") if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")])
        print(f"\n=== ROOT: {top} (total videos={len(vids)}) ===")
        by_parent = Counter(p.parent.name for p in vids)
        print(f"  unique sentence/parent dirs: {len(by_parent)}")
        for name, cnt in sorted(by_parent.items())[:120]:
            print(f"    {cnt:4d}  {name}")
        if vids:
            sample_stats = []
            step = max(1, len(vids) // 25)
            for vp in vids[::step][:25]:
                st = inspect_video(vp)
                if st:
                    st["name"] = vp.name
                    st["parent"] = vp.parent.name
                    st["rel"] = str(vp.relative_to(inp))
                    sample_stats.append(st)
            print("  sample stats:")
            for s in sample_stats[:15]:
                print("   ", s)
            durs = [s["dur"] for s in sample_stats]
            if durs:
                print(f"  dur min={min(durs)} median={sorted(durs)[len(durs)//2]} max={max(durs)}")
        report[top.name] = {"total_videos": len(vids), "num_dirs": len(by_parent), "dirs": dict(sorted(by_parent.items()))}

        # Check nested dataset subdirs (Kaggle mounts /kaggle/input/datasets/<user>/<slug>)
        if top.name == "datasets":
            for user_d in sorted(top.iterdir()):
                for ds_d in sorted(user_d.iterdir()):
                    sub_v = sorted([p for p in ds_d.rglob("*") if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")])
                    bp = Counter(p.parent.name for p in sub_v)
                    print(f"\n--- SUBDATASET: {user_d.name}/{ds_d.name} vids={len(sub_v)} dirs={len(bp)} ---")
                    for k, v in sorted(bp.items())[:120]:
                        print(f"    {v:4d}  {k}")
                    st_l = []
                    for vp in sub_v[::max(1, len(sub_v)//12)][:12]:
                        st = inspect_video(vp)
                        if st:
                            st["rel"] = str(vp.relative_to(ds_d))
                            st_l.append(st)
                    for s in st_l:
                        print("   ", s)
                    report[f"{user_d.name}/{ds_d.name}"] = {"total_videos": len(sub_v), "num_dirs": len(bp), "dirs": dict(sorted(bp.items())), "samples": st_l}

    Path("/kaggle/working/probe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n[DONE] Saved probe_report.json")


if __name__ == "__main__":
    main()

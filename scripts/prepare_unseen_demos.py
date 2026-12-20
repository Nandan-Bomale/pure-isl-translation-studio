import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


def concat_clips_ffmpeg(clip_paths, out_mp4: Path, target_w: int = 960, target_h: int = 540):
    """Re-encode & concatenate heterogeneous .MOV/.mp4 clips cleanly into a smooth continuous MP4."""
    tmp_dir = out_mp4.parent / "_tmp_parts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    part_files = []
    for idx, cp in enumerate(clip_paths):
        part = tmp_dir / f"part_{idx:02d}.mp4"
        cmd = [
            "ffmpeg", "-y", "-i", str(cp),
            "-vf", f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,fps=25",
            "-an", "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", str(part),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and part.exists():
            part_files.append(part)

    if not part_files:
        return False

    list_txt = tmp_dir / "list.txt"
    list_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in part_files), encoding="utf-8")
    res = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_txt), "-c", "copy", str(out_mp4)],
        capture_output=True, text=True,
    )
    for pf in part_files:
        pf.unlink(missing_ok=True)
    list_txt.unlink(missing_ok=True)
    return res.returncode == 0 and out_mp4.exists()


def main():
    out_dir = Path("data/unseen_test_demos")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build continuous multi-sign conversation MP4s strictly from held-out INCLUDE TEST split signers!
    df = pd.read_csv("data/manifest_include.csv")
    test_ids = set(json.load(open("data/splits_include/test.json")))
    df_test = df[df["clip_id"].isin(test_ids)]
    by_cls = {}
    for _, r in df_test.iterrows():
        vp = Path(str(r["video_path"]))
        if vp.exists():
            by_cls.setdefault(str(r["text"]), []).append(vp)

    convos = [
        ("unseen_test_convo_1_greeting.mp4", ["Hello", "How are you", "I", "Alright", "Thank you"]),
        ("unseen_test_convo_2_morning_summer.mp4", ["Good Morning", "Today", "we", "Pleased", "Summer"]),
        ("unseen_test_convo_3_tomorrow_friday.mp4", ["Good evening", "Tomorrow", "Friday", "they", "Good night"]),
        ("unseen_test_convo_4_seasons_time.mp4", ["Yesterday", "Winter", "Today", "Spring", "Thank you"]),
    ]
    for fname, glosses in convos:
        if all(g in by_cls for g in glosses):
            chosen = [by_cls[g][0] for g in glosses]
            out_p = out_dir / fname
            ok = concat_clips_ffmpeg(chosen, out_p)
            print(f"[Unseen Test Set B] {fname} ({' -> '.join(glosses)}): {'OK' if ok else 'FAIL'}")

    # 2. Download completely external real-world ISLRTC unseen studio signers and stitch into a convo MP4
    api = HfApi()
    repo = "silentone0725/Indian_Sign_Language_Data.gov_Rencoded"
    all_files = api.list_repo_files(repo, repo_type="dataset")
    want = ["Good_Morning.mp4", "How_Are_You.mp4", "Thank_You.mp4", "Summer.mp4", "Winter.mp4", "Today.mp4", "Tomorrow.mp4", "Hello.mp4"]
    ext_clips = []
    for target_base in want:
        matches = [f for f in all_files if f.lower().endswith("/" + target_base.lower())]
        if matches:
            try:
                local_f = hf_hub_download(repo, matches[0], repo_type="dataset")
                ext_clips.append((target_base.replace(".mp4", "").replace("_", " "), Path(local_f)))
            except Exception as e:
                print(f"[HF Warn] {target_base}: {e}")

    if len(ext_clips) >= 3:
        out_ext = out_dir / "external_unseen_islrtc_convo.mp4"
        ok = concat_clips_ffmpeg([p for _, p in ext_clips], out_ext)
        print(f"[External HF ISLRTC] external_unseen_islrtc_convo.mp4 ({' -> '.join(n for n,_ in ext_clips)}): {'OK' if ok else 'FAIL'}")

    # 3. Download real continuous YouTube ISL Greetings & Conversation lesson (short, trimmed cleanly)
    yt_specs = [
        ("external_youtube_isl_greetings_lesson.mp4", "https://www.youtube.com/watch?v=sLqdPipf1UM", None),
        ("external_youtube_isl_greetings_intro.mp4", "https://www.youtube.com/watch?v=U5LSlcD8xPg", "00:00:05-00:00:28"),
    ]
    for fname, url, sec in yt_specs:
        out_yt = out_dir / fname
        if out_yt.exists():
            continue
        cmd = ["yt-dlp", "-f", "mp4[height<=480]/best[height<=480]", "-o", str(out_yt)]
        if sec:
            cmd.extend(["--download-sections", f"*{sec}"])
        cmd.append(url)
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(f"[External YouTube] {fname}: {'OK' if (res.returncode == 0 and out_yt.exists()) else res.stderr[-200:]}")


if __name__ == "__main__":
    main()

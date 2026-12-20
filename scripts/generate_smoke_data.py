import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


def generate_synthetic_smoke_videos(num_videos: int = 10, num_frames: int = 36, fps: int = 12):
    """Generate small synthetic test video clips to validate extraction & training pipelines."""
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    sample_sentences = [
        "Birbal started smiling and drew a longer line.",
        "Discuss with your partner what Birbal would do.",
        "Now read further and examine the result.",
        "Under the drawn line he drew another line.",
        "One day Akbar drew a line on the floor.",
        "Make this line shorter without erasing it.",
        "The court members looked at the line in surprise.",
        "Nobody knew what to do with the challenge.",
        "Birbal went near the line and made it longer.",
        "Everyone in the royal court was impressed."
    ]

    manifest_rows = []

    for i in range(num_videos):
        clip_id = f"smoke_clip_{i:03d}"
        video_filename = f"{clip_id}.mp4"
        video_path = raw_dir / video_filename
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, fps, (640, 480))

        # Generate frames with a moving person-like figure (torso, head, hands)
        for t in range(num_frames):
            frame = np.ones((480, 640, 3), dtype=np.uint8) * 230  # Light background

            # Head
            cv2.circle(frame, (320, 150), 40, (180, 150, 120), -1)
            # Torso
            cv2.rectangle(frame, (260, 200), (380, 380), (80, 80, 180), -1)
            # Left Hand (moving continuously)
            lh_x = int(220 + 30 * np.sin(t * 0.3))
            lh_y = int(280 + 40 * np.cos(t * 0.3))
            cv2.circle(frame, (lh_x, lh_y), 18, (180, 150, 120), -1)
            # Right Hand (moving continuously)
            rh_x = int(420 + 30 * np.cos(t * 0.3))
            rh_y = int(280 + 40 * np.sin(t * 0.3))
            cv2.circle(frame, (rh_x, rh_y), 18, (180, 150, 120), -1)

            writer.write(frame)

        writer.release()

        manifest_rows.append({
            "clip_id": clip_id,
            "video_path": str(video_path).replace("\\", "/"),
            "text": sample_sentences[i % len(sample_sentences)],
            "duration": num_frames / fps,
            "fps": fps,
            "source_video": f"smoke_source_{i // 2:02d}",
            "split": "train" if i < 6 else ("dev" if i < 8 else "test")
        })

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv("data/manifest.csv", index=False)
    print(f"Generated {num_videos} synthetic test videos in {raw_dir} and saved data/manifest.csv")


if __name__ == "__main__":
    generate_synthetic_smoke_videos()

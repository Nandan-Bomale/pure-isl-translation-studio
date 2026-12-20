import os
import sys
sys.path.insert(0, ".")
from src.inference.sign_spotter import SlidingWindowSignSpotter

spotter = SlidingWindowSignSpotter(checkpoint_path="checkpoints/best_include_cls.pt")

print("=== Test 1: Isolated Signs ===")
for label, path in [
    ("Hello", "data/raw/include/Greetings_1of2/Greetings/01. Hello/MVI_0029.MOV"),
    ("Good Morning", "data/raw/include/Greetings_1of2/Greetings/51. Good Morning/MVI_0042.MOV"),
    ("How are you", "data/raw/include/Greetings_1of2/Greetings/49. How are you/MVI_0042.MOV"),
]:
    if os.path.exists(path):
        dets, _ = spotter.spot_signs_from_video(path)
        print(f"[{label}]:")
        for d in dets:
            print(f"   {d['label']} ({d['conf']*100:.1f}%)")

print("\n=== Test 2: Continuous Video unseen_test_convo_1_greeting.mp4 ===")
vp = "data/unseen_test_demos/unseen_test_convo_1_greeting.mp4"
if os.path.exists(vp):
    dets, _ = spotter.spot_signs_from_video(vp)
    print("Continuous detections:")
    for d in dets:
        print(f"   [{d['start_s']}s - {d['end_s']}s]: {d['label']} ({d['conf']*100:.1f}%)")

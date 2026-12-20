import os
import sys
sys.path.insert(0, ".")
from src.inference.sign_spotter import SlidingWindowSignSpotter
from src.models.conversation_engine import ConversationRealizer

spotter = SlidingWindowSignSpotter(checkpoint_path="checkpoints/best_include_cls.pt")
realizer = ConversationRealizer()

vp = "data/unseen_test_demos/real_convo_FUE2HWmUIS8.mp4"
dets, _ = spotter.spot_signs_from_video(vp, min_conf=0.60)
print(f"Detections on {vp}:")
for d in dets:
    print(f"   [{d['start_s']}s - {d['end_s']}s]: {d['label']} ({d['conf']*100:.1f}%)")
sentence = realizer.realize([d["label"] for d in dets])
print(f"Sentence: {sentence}")

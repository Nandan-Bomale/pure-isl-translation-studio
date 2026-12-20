import os
import sys
sys.path.insert(0, ".")
from src.inference.sign_spotter import SlidingWindowSignSpotter
from src.models.conversation_engine import ConversationRealizer

spotter = SlidingWindowSignSpotter(checkpoint_path="checkpoints/best_include_cls.pt")
realizer = ConversationRealizer()

convos = [
    ("unseen_test_convo_1_greeting.mp4", ["Hello", "How are you", "I", "Alright", "Thank you"]),
    ("unseen_test_convo_2_morning_summer.mp4", ["Good Morning", "Today", "we", "Pleased", "Summer"]),
    ("unseen_test_convo_3_tomorrow_friday.mp4", ["Good evening", "Tomorrow", "Friday", "they", "Good night"]),
    ("unseen_test_convo_4_seasons_time.mp4", ["Yesterday", "Winter", "Today", "Spring", "Thank you"]),
]

for fname, gold in convos:
    vp = os.path.join("data/unseen_test_demos", fname)
    if os.path.exists(vp):
        dets, _ = spotter.spot_signs_from_video(vp, min_conf=0.45)
        detected_labels = [d["label"] for d in dets]
        sentence = realizer.realize(detected_labels)
        print(f"\n[{fname}]")
        print(f"  Gold Signs: {' -> '.join(gold)}")
        det_str = ' -> '.join([f"{d['label']} ({d['conf']*100:.0f}%)" for d in dets])
        print(f"  Detected  : {det_str}")
        print(f"  Sentence  : {sentence}")

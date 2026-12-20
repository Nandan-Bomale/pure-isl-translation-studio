import sys
sys.path.insert(0, ".")
from scripts.web_app import StudioEngine

engine = StudioEngine()

for p in [
    "data/unseen_test_demos/real_convo_doctor_advice.mp4",
    "data/unseen_test_demos/external_unseen_islrtc_convo.mp4"
]:
    res = engine.process_video_file(p, orig_filename=p.split("/")[-1])
    print("\n" + "="*60)
    print("VIDEO:", p)
    print("ENSEMBLE PRED:", res.get("ensemble_pred"))
    print("ENGLISH SEQ2SEQ:", res.get("seq2seq_en"))
    print("HINDI:", res.get("hi_text"))
    print("KANNADA:", res.get("kn_text"))
    print("TOP3:", res.get("top3_str"))

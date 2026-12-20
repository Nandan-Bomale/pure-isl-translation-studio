import sys
sys.path.insert(0, ".")
import glob, torch, numpy as np
from src.features.keypoints import KeypointExtractor
from src.utils import load_config
from src.inference.sign_spotter import SlidingWindowSignSpotter

cfg = load_config('configs/include_v2.yaml')
spotter = SlidingWindowSignSpotter(cfg, checkpoint_path='checkpoints/best_include_cls.pt')

for p in [
    'data/raw/include/Greetings_1of2/Greetings/48. Hello/MVI_0029.MOV',
    'data/raw/include/Greetings_1of2/Greetings/49. Thank you/MVI_0006.MOV',
    'data/raw/include/Greetings_1of2/Greetings/47. Good Morning/MVI_0042.MOV'
]:
    k = spotter.ke.extract_from_video(p)
    dets = spotter.spot_signs_from_features(k)
    print(p, '->', [(d['label'], f"{d['conf']*100:.1f}%") for d in dets])

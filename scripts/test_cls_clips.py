import glob
import os
import sys
sys.path.insert(0, ".")
import numpy as np
import torch
from src.features.keypoints import KeypointExtractor
from src.models.sign_classifier import SignActionClassifier
from src.utils import load_config

ck = torch.load('checkpoints/best_include_cls.pt', map_location='cpu', weights_only=False)
s_dims = ck.get('stream_dims')
if s_dims is None:
    sd = ck['model_state_dict']
    s_dims = {s: int(sd[f'proj.{s}.0.weight'].shape[1]) for s in ck['cfg']['model']['streams']}
m = SignActionClassifier(cfg=ck['cfg'], class_names=ck['class_names'], stream_dims=s_dims, stem_strides=ck.get('stem_strides')).eval()
m.load_state_dict(ck['model_state_dict'])

cfg = ck['cfg']
ke = KeypointExtractor(cfg, running_mode='IMAGE')

clips = [
    ('Hello', 'data/raw/include/Greetings_1of2/Greetings/01. Hello/MVI_0029.MOV'),
    ('Good Morning', 'data/raw/include/Greetings_1of2/Greetings/51. Good Morning/MVI_0042.MOV'),
    ('How are you', 'data/raw/include/Greetings_1of2/Greetings/49. How are you/MVI_0042.MOV'),
    ('Thank you', 'data/raw/include/Greetings_1of2/Greetings/50. Thank you/MVI_0006.MOV'),
]

for label, vp in clips:
    if not os.path.exists(vp):
        print(f'File not found: {vp}')
        continue
    k = ke.extract_from_video(vp)
    kt = torch.from_numpy(k.astype(np.float32)).unsqueeze(0)
    mk = torch.ones((1, len(k)), dtype=torch.bool)
    with torch.no_grad():
        logits, _ = m({'K': kt}, mask=mk)
        probs = torch.softmax(logits[0], dim=-1)
        top3_idx = torch.topk(probs, 3).indices.tolist()
        top3_val = torch.topk(probs, 3).values.tolist()
        res_str = ', '.join([f"{ck['class_names'][i]}: {v*100:.1f}%" for i, v in zip(top3_idx, top3_val)])
        print(f"[{label}] ({vp}) -> {res_str}")

import sys
sys.path.insert(0, ".")
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.models.lora_utils import apply_lora_to_decoder

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
lm_name = 'google/flan-t5-base'
ck = torch.load('checkpoints/best_gloss2conv.pt', map_location='cpu', weights_only=False)
lora_cfg = ck.get('lora_cfg', {'r': 16, 'alpha': 32})
print('lora_cfg:', lora_cfg)

tok = AutoTokenizer.from_pretrained(lm_name, local_files_only=True)
dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
base_lm = AutoModelForSeq2SeqLM.from_pretrained(lm_name, torch_dtype=dtype, local_files_only=True)
lm = apply_lora_to_decoder(
    base_lm,
    r=lora_cfg.get('r', 16),
    alpha=lora_cfg.get('alpha', 32),
    dropout=0.05,
    target_modules=['q', 'k', 'v', 'o', 'wi', 'wo'],
)
lm.load_state_dict(ck['model_state_dict'], strict=False)
lm.to(device).eval()

tests = [
    'Hello | How are you | Alright | Thank you',
    'Good Morning | How are you',
    'Good Morning | Today | we | Pleased | Summer',
    'Are you free today',
    'He came by train',
    'Take care of yourself'
]

for t in tests:
    inp = f'Convert Indian Sign Language glosses to fluent conversational English: {t}'
    inputs = tok(inp, return_tensors='pt').to(device)
    with torch.no_grad():
        out = lm.generate(**inputs, max_new_tokens=48, num_beams=4)
    res = tok.decode(out[0], skip_special_tokens=True)
    print(f'Glosses: [{t}] -> Sentence: "{res}"')

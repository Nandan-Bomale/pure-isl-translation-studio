"""Local Journal Profiler & Indic Back-Translation Adequacy Check.

Measures on the local workstation GPU (RTX 3050 Laptop 4 GB VRAM):
  1. Component-level latency & peak VRAM (MediaPipe 384px, rtmlib Wholebody 512px,
     ST-GCN + mT5-base beam=1/4, MarianMT EN->HI, NLLB-200 EN->KN).
  2. Real Indic Round-Trip Back-Translation Adequacy Check on held-out test sentences
     (EN -> HI -> EN via Helsinki-NLP/opus-mt-hi-en,
      EN -> KN -> EN via facebook/nllb-200-distilled-600M kan_Knda -> eng_Latn),
     reporting BLEU-4, ROUGE-L, chrF (clearly flagged as automatic check pending human eval).
  3. Sample qualitative EN / HI / KN translations saved to report/journal_local_profile.json.
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-json", default="report/journal_v3_results.json")
    parser.add_argument("--fallback-json", default="report/pure_isl_hd_eval.json")
    parser.add_argument("--out", default="report/journal_local_profile.json")
    parser.add_argument("--video", default="data/continuous_eval_clips/islvt_44_test.mp4")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Profile] Device={device} ({gpu_name})", flush=True)

    out: Dict[str, Any] = {
        "hardware": {"device": str(device), "gpu_name": gpu_name},
        "components": {},
        "indic_roundtrip": {},
    }

    # 1. Load held-out unique test sentences
    ej = Path(args.eval_json)
    if not ej.exists():
        ej = Path(args.fallback_json)
    rep = json.loads(ej.read_text(encoding="utf-8"))
    ex_all = rep.get("splits", {}).get("test_overall", {}).get("examples", [])
    # Deduplicate by ref sentence so we evaluate every unique held-out sentence cleanly
    seen = set()
    uniq_refs: List[str] = []
    for e in ex_all:
        r = str(e.get("ref", "")).strip()
        if r and r.lower() not in seen:
            seen.add(r.lower())
            uniq_refs.append(r)
    if not uniq_refs:
        # Fallback: pull from benchmarks.json
        bm_p = Path("data/continuous_eval_clips/benchmarks.json")
        if bm_p.exists():
            for b in json.loads(bm_p.read_text(encoding="utf-8")):
                r = str(b.get("gold_text", "")).strip()
                if r and r.lower() not in seen:
                    seen.add(r.lower())
                    uniq_refs.append(r)
    print(f"[Profile] Source={ej} | unique held-out sentences={len(uniq_refs)}", flush=True)

    # 2. Sample video frames for tracking latency benchmarks
    vp = Path(args.video)
    if not vp.exists():
        mp4s = list(Path("data/continuous_eval_clips").glob("*.mp4"))
        vp = mp4s[0] if mp4s else vp
    cap = cv2.VideoCapture(str(vp))
    frames_bgr = []
    while cap.isOpened() and len(frames_bgr) < 60:
        ok, f = cap.read()
        if not ok:
            break
        frames_bgr.append(f)
    cap.release()
    print(f"[Profile] Video={vp.name} ({len(frames_bgr)} frames)", flush=True)

    # 2A. MediaPipe Holistic Landmarker (384px LIVE)
    from src.features.keypoints import KeypointExtractor
    from src.utils import load_config
    cfg_mp = load_config("configs/include_v2.yaml") if Path("configs/include_v2.yaml").exists() else load_config("configs/include_laptop.yaml")
    ke = KeypointExtractor(cfg_mp, running_mode="VIDEO")
    t_mp = []
    for i, f in enumerate(frames_bgr[:40]):
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        ke.detect_landmarks_raw_and_unpadded(rgb, timestamp_ms=i * 40, target_size=384)
        t_mp.append((time.perf_counter() - t0) * 1000.0)
    out["components"]["mediapipe_384px_live"] = {
        "mean_ms": round(float(np.mean(t_mp[5:])), 2),
        "p95_ms": round(float(np.percentile(t_mp[5:], 95)), 2),
        "fps_equiv": round(1000.0 / max(float(np.mean(t_mp[5:])), 1e-3), 1),
        "device": "CPU (XNNPACK)",
    }
    print(f"  MediaPipe 384px: {out['components']['mediapipe_384px_live']}", flush=True)
    del ke; gc.collect()

    # 2B. rtmlib Wholebody Lightweight (512px)
    from rtmlib import Wholebody
    wb = Wholebody(to_openpose=False, mode="lightweight", backend="onnxruntime", device="cpu")
    def _rz512(im):
        h, w = im.shape[:2]
        if max(h, w) <= 512: return im
        s = 512.0 / max(h, w)
        return cv2.resize(im, (max(2, int(round(w * s)) // 2 * 2), max(2, int(round(h * s)) // 2 * 2)))
    f512 = [_rz512(f) for f in frames_bgr[:20]]
    wb(f512[0])
    t_rt = []
    for f in f512[1:16]:
        t0 = time.perf_counter()
        wb(f)
        t_rt.append((time.perf_counter() - t0) * 1000.0)
    out["components"]["rtmlib_wholebody_512px"] = {
        "mean_ms_per_frame": round(float(np.mean(t_rt)), 2),
        "p95_ms_per_frame": round(float(np.percentile(t_rt, 95)), 2),
        "fps_equiv": round(1000.0 / max(float(np.mean(t_rt)), 1e-3), 1),
        "device": "CPU (ONNXRuntime)",
    }
    print(f"  rtmlib 512px: {out['components']['rtmlib_wholebody_512px']}", flush=True)
    del wb; gc.collect()

    # 2C. Uni-Sign COCO-133 ST-GCN + mT5-base LoRA (VRAM + beam=1/4 latency)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    from src.models.unisign_lora import UniSignLoRAModel
    ck_path = "checkpoints/unisign_pure_isl_v3_soup.pt"
    if not Path(ck_path).exists():
        ck_path = "checkpoints/unisign_pure_isl_hd_best.pt"
    ck_meta = torch.load(ck_path, map_location="cpu", weights_only=False).get("meta", {})
    m = UniSignLoRAModel(
        pretrained_ckpt="checkpoints/unisign/openasl_pose_only_slt.pth",
        use_lora=True,
        lora_r=int(ck_meta.get("lora_r", 32)),
        lora_alpha=int(ck_meta.get("lora_alpha", 64)),
        enable_grad_ckpt=False,
        modules_to_save=ck_meta.get("modules_to_save", None),
    )
    m.load_lora_adapter(ck_path)
    m.prompt_text = ck_meta.get("prompt", "Translate Indian Sign Language video to English: ")
    m.to(device).eval()
    dummy = {
        "body": torch.randn((1, 48, 9, 3), device=device),
        "left": torch.randn((1, 48, 21, 3), device=device),
        "right": torch.randn((1, 48, 21, 3), device=device),
        "face_all": torch.randn((1, 48, 18, 3), device=device),
        "attention_mask": torch.ones((1, 48), dtype=torch.long, device=device),
    }
    for nb in (1, 4):
        with torch.no_grad():
            m.generate_text(dummy, max_new_tokens=32, num_beams=nb)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            with torch.no_grad():
                m.generate_text(dummy, max_new_tokens=32, num_beams=nb)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        out["components"][f"unisign_mt5_beam{nb}_48f"] = {
            "mean_ms": round(float(np.mean(ts)), 1),
            "p95_ms": round(float(np.percentile(ts, 95)), 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0,
            "checkpoint": ck_path,
        }
        print(f"  Uni-Sign beam={nb}: {out['components'][f'unisign_mt5_beam{nb}_48f']}", flush=True)
    del m, dummy; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    # 3. Indic NMT Latency + Real Round-Trip Back-Translation Adequacy Check
    import sacrebleu
    from rouge_score import rouge_scorer
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    # 3A. Hindi: Helsinki-NLP/opus-mt-en-hi -> Helsinki-NLP/opus-mt-hi-en
    try:
        from src.models.indic_translator import IndicTranslator
        en_hi = IndicTranslator("hi", device=device)
        _ = en_hi.translate(["Good morning."])  # warmup lazy load
        t0 = time.perf_counter()
        hi_outs = []
        for i in range(0, len(uniq_refs), 16):
            hi_outs.extend(en_hi.translate(uniq_refs[i:i + 16]))
        dt_hi = (time.perf_counter() - t0) * 1000.0 / max(1, len(uniq_refs))
        out["components"]["marian_en_hi"] = {"mean_ms_per_sent": round(dt_hi, 1), "count": len(uniq_refs)}
        del en_hi; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        tok_he = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-hi-en")
        mod_he = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-hi-en").to(device).eval()
        bt_en_hi = []
        with torch.no_grad():
            for i in range(0, len(hi_outs), 16):
                batch = hi_outs[i:i + 16]
                enc = tok_he(batch, return_tensors="pt", padding=True, truncation=True).to(device)
                gen = mod_he.generate(**enc, max_new_tokens=64, num_beams=4)
                bt_en_hi.extend([t.strip() for t in tok_he.batch_decode(gen, skip_special_tokens=True)])
        del tok_he, mod_he; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        out["indic_roundtrip"]["hindi_en_hi_en"] = {
            "count": len(uniq_refs),
            "forward_model": "Helsinki-NLP/opus-mt-en-hi",
            "backward_model": "Helsinki-NLP/opus-mt-hi-en",
            "bleu_4": round(float(sacrebleu.corpus_bleu(bt_en_hi, [uniq_refs]).score), 2),
            "chrf": round(float(sacrebleu.corpus_chrf(bt_en_hi, [uniq_refs]).score), 2),
            "rouge_l": round(float(np.mean([rs.score(r, h)["rougeL"].fmeasure for r, h in zip(uniq_refs, bt_en_hi)])) * 100.0, 2),
            "note": "Automatic round-trip back-translation adequacy check; does not replace native speaker evaluation.",
            "samples": [{"en": e, "hi": h, "bt_en": b} for e, h, b in zip(uniq_refs[:10], hi_outs[:10], bt_en_hi[:10])],
        }
        print(f"  EN->HI->EN: B4={out['indic_roundtrip']['hindi_en_hi_en']['bleu_4']} RL={out['indic_roundtrip']['hindi_en_hi_en']['rouge_l']} chrF={out['indic_roundtrip']['hindi_en_hi_en']['chrf']}", flush=True)
    except Exception as e:
        out["indic_roundtrip"]["hindi_error"] = str(e)
        print(f"  [Warn] Hindi round-trip failed: {e}", flush=True)

    # 3B. Kannada: NLLB-200 eng_Latn -> kan_Knda -> eng_Latn
    try:
        from src.models.indic_translator import IndicTranslator
        en_kn = IndicTranslator("kn", device=device)
        _ = en_kn.translate(["Good morning."])  # warmup lazy load
        t0 = time.perf_counter()
        kn_outs = []
        for i in range(0, len(uniq_refs), 8):
            kn_outs.extend(en_kn.translate(uniq_refs[i:i + 8]))
        dt_kn = (time.perf_counter() - t0) * 1000.0 / max(1, len(uniq_refs))
        out["components"]["nllb200_en_kn"] = {"mean_ms_per_sent": round(dt_kn, 1), "count": len(uniq_refs)}
        # Reuse loaded NLLB model for kan_Knda -> eng_Latn if accessible
        tok_n = en_kn.tokenizer
        mod_n = en_kn.model
        tok_n.src_lang = "kan_Knda"
        eng_id = tok_n.convert_tokens_to_ids("eng_Latn")
        bt_en_kn = []
        with torch.no_grad():
            for i in range(0, len(kn_outs), 8):
                batch = kn_outs[i:i + 8]
                enc = tok_n(batch, return_tensors="pt", padding=True, truncation=True).to(device)
                gen = mod_n.generate(**enc, forced_bos_token_id=eng_id, max_new_tokens=64, num_beams=4)
                bt_en_kn.extend([t.strip() for t in tok_n.batch_decode(gen, skip_special_tokens=True)])
        del en_kn, tok_n, mod_n; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        out["indic_roundtrip"]["kannada_en_kn_en"] = {
            "count": len(uniq_refs),
            "model": "facebook/nllb-200-distilled-600M",
            "bleu_4": round(float(sacrebleu.corpus_bleu(bt_en_kn, [uniq_refs]).score), 2),
            "chrf": round(float(sacrebleu.corpus_chrf(bt_en_kn, [uniq_refs]).score), 2),
            "rouge_l": round(float(np.mean([rs.score(r, h)["rougeL"].fmeasure for r, h in zip(uniq_refs, bt_en_kn)])) * 100.0, 2),
            "note": "Automatic round-trip back-translation adequacy check; does not replace native speaker evaluation.",
            "samples": [{"en": e, "kn": k, "bt_en": b} for e, k, b in zip(uniq_refs[:10], kn_outs[:10], bt_en_kn[:10])],
        }
        print(f"  EN->KN->EN: B4={out['indic_roundtrip']['kannada_en_kn_en']['bleu_4']} RL={out['indic_roundtrip']['kannada_en_kn_en']['rouge_l']} chrF={out['indic_roundtrip']['kannada_en_kn_en']['chrf']}", flush=True)
    except Exception as e:
        out["indic_roundtrip"]["kannada_error"] = str(e)
        print(f"  [Warn] Kannada round-trip failed: {e}", flush=True)

    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()

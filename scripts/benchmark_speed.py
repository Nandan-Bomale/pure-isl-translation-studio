import time
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from src.utils import load_config, get_device


def benchmark_components(config_path: str = "configs/laptop.yaml"):
    cfg = load_config(config_path)
    device = get_device()
    use_bf16 = cfg.get("train", {}).get("precision") == "bf16" and torch.cuda.is_bf16_supported()

    print("\n================ Hardware & Component Benchmark ================")
    print(f"Device: {device} | Autocast: {'bfloat16' if use_bf16 else 'float16'}")

    # 1. Benchmark Synthetic VideoMAE forward pass (Stream V)
    print("\n[1/3] Benchmarking VideoMAE forward pass (sliding window 16 frames)...")
    try:
        from transformers import AutoImageProcessor, VideoMAEModel
        model_name = cfg.get("features", {}).get("video", {}).get("model", "MCG-NJU/videomae-base-finetuned-kinetics")
        v_model = VideoMAEModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32
        ).to(device)
        v_model.eval()

        # Dummy batch of 4 windows: (B=4, C=3, T=16, H=224, W=224)
        dummy_pixel_values = torch.randn(4, 3, 16, 224, 224, dtype=torch.float16 if device.type == "cuda" else torch.float32, device=device)
        
        # Warmup
        for _ in range(3):
            with torch.no_grad():
                _ = v_model(pixel_values=dummy_pixel_values)
        if device.type == "cuda":
            torch.cuda.synchronize()

        # Timed runs
        iters = 10
        t0 = time.time()
        for _ in range(iters):
            with torch.no_grad():
                _ = v_model(pixel_values=dummy_pixel_values)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dur = time.time() - t0
        windows_per_sec = (iters * 4) / dur
        print(f"  Throughput: {windows_per_sec:.1f} windows/second")
        print(f"  Latency per 16-frame window: {1000 / (windows_per_sec + 1e-5):.1f} ms")
    except Exception as e:
        print(f"  VideoMAE benchmark skipped / pending install: {e}")

    # 2. Benchmark MediaPipe Holistic (Stream K)
    print("\n[2/3] Benchmarking MediaPipe Holistic landmark extraction...")
    try:
        import mediapipe as mp
        mp_holistic = mp.solutions.holistic
        holistic = mp_holistic.Holistic(static_image_mode=False, model_complexity=1)
        dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Warmup
        for _ in range(5):
            _ = holistic.process(dummy_frame)

        t0 = time.time()
        frame_iters = 30
        for _ in range(frame_iters):
            _ = holistic.process(dummy_frame)
        dur = time.time() - t0
        fps = frame_iters / dur
        print(f"  Throughput: {fps:.1f} frames/second")
    except Exception as e:
        print(f"  MediaPipe benchmark skipped / pending install: {e}")

    # 3. Benchmark Seq2Seq Translation Decoder (flan-t5-base)
    print("\n[3/3] Benchmarking flan-t5-base decoder forward pass...")
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        lm_name = cfg.get("model", {}).get("lm", "google/flan-t5-base")
        lm = AutoModelForSeq2SeqLM.from_pretrained(
            lm_name,
            torch_dtype=torch.bfloat16 if use_bf16 else torch.float16
        ).to(device)
        lm.eval()

        dummy_embeds = torch.randn(4, 25, lm.config.d_model, dtype=torch.bfloat16 if use_bf16 else torch.float16, device=device)
        dummy_mask = torch.ones(4, 25, dtype=torch.long, device=device)
        dummy_labels = torch.randint(1, 100, (4, 15), device=device)

        with torch.no_grad():
            out = lm(inputs_embeds=dummy_embeds, attention_mask=dummy_mask, labels=dummy_labels)
        print(f"  Forward pass successful! Loss: {out.loss.item():.4f}")
        if device.type == "cuda":
            print(f"  Peak VRAM used: {torch.cuda.max_memory_allocated(0) / (1024**2):.1f} MB")
    except Exception as e:
        print(f"  LM benchmark skipped / pending install: {e}")

    print("\n================================================================\n")


if __name__ == "__main__":
    benchmark_components()

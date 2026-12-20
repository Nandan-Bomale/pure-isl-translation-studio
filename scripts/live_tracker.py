import argparse
import collections
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import load_config, get_device
from src.features.keypoints import KeypointExtractor
from src.models.sign_classifier import SignActionClassifier
from src.models.sign_translator import SignTranslator
from src.models.lora_utils import apply_lora_to_decoder
from src.models.indic_translator import IndicTranslator
from src.train.train_classifier import interpolate_dropped_hands
from src.visualization.hud import draw_futuristic_hands_and_pose, draw_hud_header_and_footer


def run_live_tracker(config_path: str = "configs/laptop.yaml", checkpoint_path: str = "checkpoints/best.pt", camera_index: int = 0):
    cfg = load_config(config_path)
    device = get_device()
    print("\n=======================================================")
    print("   🇮🇳 ISL FUTURISTIC NEURAL LIVE TRACKER (60 FPS)   ")
    print("=======================================================")
    print(f"[Live] Initializing MediaPipe tracker and models on {device}...")

    ke = KeypointExtractor(cfg, running_mode="VIDEO")

    # Prefer high-accuracy real-time Stream-K classifier if available
    classifier = None
    for cand in ["checkpoints/best_include_cls.pt", "checkpoints/best_seasons_cls.pt", "checkpoints/best_csltr_cls.pt"]:
        if os.path.exists(cand):
            ckpt = torch.load(cand, map_location=device, weights_only=False)
            sd = ckpt["model_state_dict"]
            s_dims = ckpt.get("stream_dims")
            if s_dims is None:
                s_dims = {"K": int(sd["proj.K.0.weight"].shape[0])} if "proj.K.0.weight" in sd else None
            classifier = SignActionClassifier(
                cfg=ckpt["cfg"],
                class_names=ckpt["class_names"],
                stream_dims=s_dims,
                stem_strides=ckpt.get("stem_strides"),
            ).to(device)
            classifier.load_state_dict(ckpt["model_state_dict"])
            classifier.eval()
            print(f"[Live] Loaded classifier '{cand}' ({len(ckpt['class_names'])} signs, Test Top-1={ckpt.get('test_top1', 0.0):.2f}%).")
            break

    model = None
    tokenizer = None
    if classifier is None:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        lm_name = cfg["model"].get("lm", "google/flan-t5-base")
        tokenizer = AutoTokenizer.from_pretrained(lm_name)
        base_lm = AutoModelForSeq2SeqLM.from_pretrained(
            lm_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
        )
        lora_cfg = cfg["model"].get("lora", {})
        lm = apply_lora_to_decoder(
            base_lm,
            r=lora_cfg.get("r", 16),
            alpha=lora_cfg.get("alpha", 32),
            dropout=lora_cfg.get("dropout", 0.05),
            target_modules=lora_cfg.get("targets", ["q", "v"])
        )
        model = SignTranslator(cfg, lm).to(device)
        if Path(checkpoint_path).exists():
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state_dict, strict=False)
        model.eval()

    hi_trans = IndicTranslator("hi", device=device)
    kn_trans = IndicTranslator("kn", device=device)
    indic_cache = {}

    print(f"[Live] Connecting to webcam index {camera_index}...")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[Error] Could not open camera {camera_index}. Please check camera permissions.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cv2.namedWindow("ISL Futuristic Live Tracker", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ISL Futuristic Live Tracker", 1280, 720)

    coords_buffer = collections.deque(maxlen=48)
    vis_buffer = collections.deque(maxlen=48)
    ts_buffer = collections.deque(maxlen=48)
    probs_buffer = collections.deque(maxlen=2)

    current_prediction = "Perform sign gestures..."
    hi_pred = ""
    kn_pred = ""
    fps_smooth = 30.0
    last_frame_time = time.time()
    frame_counter = 0

    print("\n[Controls]")
    print("  • Press 'SPACE' to trigger translation on recent signs")
    print("  • Press 'C' to clear buffer and prediction banner")
    print("  • Press 'Q' or 'ESC' to exit\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Live] Frame dropped or camera disconnected.")
                break

            now = time.time()
            dt = now - last_frame_time
            last_frame_time = now
            if dt > 0:
                fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / dt)

            # Extract on raw non-flipped camera orientation, draw mirrored self-view for comfort
            rgb_raw = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            plm, lhm, rhm, flm = ke.detect_landmarks(rgb_raw, timestamp_ms=int(round(now * 1000.0)))
            hands_active = (lhm is not None or rhm is not None)

            vis_raw = draw_futuristic_hands_and_pose(frame, plm, lhm, rhm)
            vis_frame = cv2.flip(vis_raw, 1)

            norm_coords, lh_vis, rh_vis = ke.landmarks_to_normalized_coords(plm, lhm, rhm, flm)
            coords_buffer.append(norm_coords)
            vis_buffer.append([lh_vis, rh_vis])
            ts_buffer.append(now)
            frame_counter += 1

            key = cv2.waitKey(1) & 0xFF
            should_infer = (key == 32) or (frame_counter % 8 == 0 and len(coords_buffer) >= 12 and hands_active)

            if should_infer and len(coords_buffer) >= 10:
                c_arr = np.stack(list(coords_buffer), axis=0)
                v_arr = np.stack(list(vis_buffer), axis=0)
                t_arr = np.array(list(ts_buffer))
                rs_c, rs_v = KeypointExtractor.resample_coords_by_time(
                    c_arr, v_arr, t_arr, target_fps=12.5, trim_idle=True,
                )
                hand_pts = rs_c[:, 27:153].reshape(len(rs_c), 42, 3)
                lh_disp = float(np.ptp(hand_pts[:, :21, :2], axis=0).max()) if (rs_v[:, 0] > 0.5).any() else 0.0
                rh_disp = float(np.ptp(hand_pts[:, 21:, :2], axis=0).max()) if (rs_v[:, 1] > 0.5).any() else 0.0
                feats_542 = KeypointExtractor.sequence_to_features(rs_c, rs_v).astype(np.float32)
                feats_542 = interpolate_dropped_hands(feats_542)
                hand_vel = float(np.linalg.norm(feats_542[-min(8, len(feats_542)):, 297:423], axis=-1).mean())

                if classifier is not None and (key == 32 or (hand_vel > 0.03 and max(lh_disp, rh_disp) >= 0.11)):
                    with torch.no_grad():
                        k_tensor = torch.from_numpy(feats_542).unsqueeze(0).to(device)
                        mask = torch.ones((1, feats_542.shape[0]), dtype=torch.bool, device=device)
                        logits, _ = classifier({"K": k_tensor}, mask=mask)
                        probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
                    probs_buffer.append(probs)
                    avg_probs = np.mean(list(probs_buffer), axis=0)
                    top2_idx = np.argsort(-avg_probs)[:2]
                    best_idx = int(top2_idx[0])
                    best_conf = float(avg_probs[best_idx])
                    margin = best_conf - float(avg_probs[int(top2_idx[1])])
                    norm_ent = float(-np.sum(avg_probs * np.log(np.clip(avg_probs, 1e-8, 1.0))) / np.log(max(len(avg_probs), 2)))
                    if (best_conf >= 0.54 and margin >= 0.18 and norm_ent <= 0.62) or key == 32:
                        pred = classifier.class_names[best_idx]
                        current_prediction = f"{pred} ({best_conf*100:.0f}%)"
                        if pred not in indic_cache:
                            hi_res = hi_trans.translate([pred])
                            kn_res = kn_trans.translate([pred])
                            indic_cache[pred] = (hi_res[0] if hi_res else "", kn_res[0] if kn_res else "")
                        hi_pred, kn_pred = indic_cache[pred]
                    else:
                        current_prediction = f"Hold / Unrecognized ({best_conf*100:.0f}%)"

            if key == ord("c") or key == ord("C"):
                coords_buffer.clear()
                vis_buffer.clear()
                probs_buffer.clear()
                current_prediction = "Buffer cleared..."
                hi_pred = ""
                kn_pred = ""

            if key == ord("q") or key == ord("Q") or key == 27:
                print("[Live] Exiting tracker...")
                break

            final_display = draw_hud_header_and_footer(
                vis_frame,
                fps=fps_smooth,
                current_prediction=current_prediction,
                hi_text=hi_pred,
                kn_text=kn_pred,
                tracking_active=hands_active
            )
            cv2.imshow("ISL Futuristic Live Tracker", final_display)

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/include_laptop.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    run_live_tracker(args.config, args.checkpoint, args.camera)

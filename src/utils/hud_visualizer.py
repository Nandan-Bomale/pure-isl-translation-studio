import cv2
import numpy as np
import time
from typing import Dict, List, Optional, Tuple

# Cyberpunk / Sci-Fi Neon BGR Color Palette
COLOR_CYAN = (255, 255, 0)         # Bright Cyan
COLOR_NEON_GREEN = (50, 255, 50)   # Electric Green
COLOR_MAGENTA = (255, 0, 255)      # Hot Magenta / Pink
COLOR_YELLOW = (0, 230, 255)       # Amber Gold
COLOR_DARK_HUD = (20, 15, 25)      # Dark Translucent Panel
COLOR_WHITE = (245, 245, 245)
COLOR_GRID = (70, 60, 80)

# MediaPipe Hand Connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # Index
    (5, 9), (9, 10), (10, 11), (11, 12),      # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),    # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),   # Pinky
    (0, 17)                                   # Wrist to Pinky base
]

FINGERTIP_INDICES = [4, 8, 12, 16, 20]

# Upper Body Pose Connections
POSE_CONNECTIONS = [
    (11, 12),  # Shoulders
    (11, 13), (13, 15),  # Left Arm
    (12, 14), (14, 16),  # Right Arm
]


def draw_glow_line(img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], color: Tuple[int, int, int], thickness: int = 2):
    """Draw a futuristic glowing anti-aliased line with double pass."""
    # Outer glow (transparent wider pass)
    cv2.line(img, pt1, pt2, (color[0] // 2, color[1] // 2, color[2] // 2), thickness + 3, cv2.LINE_AA)
    # Bright core
    cv2.line(img, pt1, pt2, color, thickness, cv2.LINE_AA)


def draw_target_reticle(img: np.ndarray, center: Tuple[int, int], radius: int = 8, color: Tuple[int, int, int] = COLOR_CYAN):
    """Draw a sci-fi target crosshair reticle on fingertip/joint."""
    cx, cy = center
    # Outer ring
    cv2.circle(img, (cx, cy), radius, color, 1, cv2.LINE_AA)
    # Inner dot
    cv2.circle(img, (cx, cy), 3, (255, 255, 255), -1, cv2.LINE_AA)
    # 4 Crosshair ticks
    tick = 3
    cv2.line(img, (cx - radius - tick, cy), (cx - radius + 1, cy), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx + radius - 1, cy), (cx + radius + tick, cy), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - radius - tick), (cx, cy - radius + 1), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy + radius - 1), (cx, cy + radius + tick), color, 1, cv2.LINE_AA)


def draw_futuristic_hands_and_pose(frame: np.ndarray, plm, lhm, rhm) -> np.ndarray:
    """Overlay glowing cyberpunk hand skeletons and upper body tracking lines."""
    h, w, _ = frame.shape
    annotated = frame.copy()

    # 1. Upper Body Pose Skeleton
    if plm is not None:
        pose_pts = {}
        for idx in [11, 12, 13, 14, 15, 16]:
            lm = plm[idx] if hasattr(plm, "__getitem__") else getattr(plm, "landmark", None)
            if lm:
                p = plm[idx]
                px = int(getattr(p, "x", 0) * w)
                py = int(getattr(p, "y", 0) * h)
                pose_pts[idx] = (px, py)

        for i1, i2 in POSE_CONNECTIONS:
            if i1 in pose_pts and i2 in pose_pts:
                draw_glow_line(annotated, pose_pts[i1], pose_pts[i2], COLOR_NEON_GREEN, thickness=3)
                cv2.circle(annotated, pose_pts[i1], 5, COLOR_NEON_GREEN, -1, cv2.LINE_AA)
                cv2.circle(annotated, pose_pts[i2], 5, COLOR_NEON_GREEN, -1, cv2.LINE_AA)

    # 2. Left and Right Hand Glowing Meshes
    for hand_landmarks, hand_color, label in [(lhm, COLOR_CYAN, "LEFT HAND"), (rhm, COLOR_MAGENTA, "RIGHT HAND")]:
        if hand_landmarks is not None:
            pts = []
            for lm in hand_landmarks:
                px = int(getattr(lm, "x", 0) * w)
                py = int(getattr(lm, "y", 0) * h)
                pts.append((px, py))

            if len(pts) >= 21:
                # Draw hand bone connections
                for p1_idx, p2_idx in HAND_CONNECTIONS:
                    draw_glow_line(annotated, pts[p1_idx], pts[p2_idx], hand_color, thickness=2)

                # Draw joint nodes
                for i, pt in enumerate(pts):
                    if i in FINGERTIP_INDICES:
                        draw_target_reticle(annotated, pt, radius=7, color=hand_color)
                    else:
                        cv2.circle(annotated, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                        cv2.circle(annotated, pt, 4, hand_color, 1, cv2.LINE_AA)

                # Wrist label HUD tag
                wx, wy = pts[0]
                tag_x = max(10, min(w - 120, wx - 40))
                tag_y = max(30, min(h - 10, wy + 25))
                cv2.rectangle(annotated, (tag_x, tag_y - 16), (tag_x + 95, tag_y + 4), (10, 10, 20), -1)
                cv2.rectangle(annotated, (tag_x, tag_y - 16), (tag_x + 95, tag_y + 4), hand_color, 1)
                cv2.putText(annotated, f"● {label}", (tag_x + 4, tag_y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_WHITE, 1, cv2.LINE_AA)

    return annotated


def draw_hud_header_and_footer(
    frame: np.ndarray,
    fps: float = 30.0,
    current_prediction: str = "",
    hi_text: str = "",
    kn_text: str = "",
    tracking_active: bool = True
) -> np.ndarray:
    """Draw semi-transparent futuristic cyber-interface header and translation banners."""
    h, w, _ = frame.shape
    overlay = frame.copy()

    # --- TOP SCI-FI STATUS BAR ---
    top_bar_height = 50
    sub_top = frame[0:top_bar_height, 0:w]
    dark_rect = np.full(sub_top.shape, (15, 12, 25), dtype=np.uint8)
    frame[0:top_bar_height, 0:w] = cv2.addWeighted(sub_top, 0.35, dark_rect, 0.65, 0)

    # Top border neon line
    cv2.line(frame, (0, top_bar_height), (w, top_bar_height), COLOR_CYAN, 1, cv2.LINE_AA)

    # Tech brackets & system title
    cv2.putText(frame, "[+]", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_CYAN, 1, cv2.LINE_AA)
    cv2.putText(frame, "ISL NEURAL INTERFACE // SPATIAL-TEMPORAL TRANSFORMER", (45, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_WHITE, 1, cv2.LINE_AA)

    # Live Status Pill
    status_text = "● LIVE TRACKING" if tracking_active else "○ STANDBY"
    status_color = COLOR_NEON_GREEN if tracking_active else (120, 120, 120)
    cv2.putText(frame, status_text, (w - 240, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, status_color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 85, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_YELLOW, 1, cv2.LINE_AA)

    # --- BOTTOM TRANSLATION HUD BANNER ---
    bot_bar_height = 90
    sub_bot = frame[h - bot_bar_height:h, 0:w]
    dark_bot = np.full(sub_bot.shape, (12, 10, 20), dtype=np.uint8)
    frame[h - bot_bar_height:h, 0:w] = cv2.addWeighted(sub_bot, 0.25, dark_bot, 0.75, 0)
    cv2.line(frame, (0, h - bot_bar_height), (w, h - bot_bar_height), COLOR_MAGENTA, 1, cv2.LINE_AA)

    # Translation Display Box
    display_pred = current_prediction if current_prediction else "Perform ISL signs in front of the camera..."
    cv2.putText(frame, "LIVE PREDICTION (ENGLISH):", (20, h - bot_bar_height + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_CYAN, 1, cv2.LINE_AA)
    cv2.putText(frame, display_pred, (20, h - bot_bar_height + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

    if hi_text:
        cv2.putText(frame, f"HINDI: {hi_text}", (w // 2, h - bot_bar_height + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 200), 1, cv2.LINE_AA)
    if kn_text:
        cv2.putText(frame, f"KANNADA: {kn_text}", (w // 2, h - bot_bar_height + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1, cv2.LINE_AA)

    return frame

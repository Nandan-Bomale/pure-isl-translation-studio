import cv2
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

# Cyberpunk / Sci-Fi Neon BGR Color Palette
COLOR_CYAN = (255, 255, 0)         # Bright Cyan
COLOR_NEON_GREEN = (50, 255, 50)   # Electric Green
COLOR_MAGENTA = (255, 0, 255)      # Hot Magenta / Pink
COLOR_YELLOW = (0, 230, 255)       # Amber Gold
COLOR_ALERT_RED = (40, 50, 240)    # Warning Red/Amber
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
    # Outer glow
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
    # Crosshair ticks
    tick = 3
    cv2.line(img, (cx - radius - tick, cy), (cx - radius + 1, cy), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx + radius - 1, cy), (cx + radius + tick, cy), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - radius - tick), (cx, cy - radius + 1), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy + radius - 1), (cx, cy + radius + tick), color, 1, cv2.LINE_AA)


def _lm_px(p, w: int, h: int) -> Tuple[int, int]:
    """Convert raw MediaPipe landmark OR isotropic unpadded landmark to exact pixel (x, y)."""
    if type(p).__name__ == "_UnpaddedLandmark":
        s = max(w, h)
        return int(getattr(p, "x", 0) * s), int(getattr(p, "y", 0) * s)
    return int(getattr(p, "x", 0) * w), int(getattr(p, "y", 0) * h)


def draw_futuristic_hands_and_pose(
    frame: np.ndarray,
    plm,
    lhm,
    rhm,
    x_offset: int = 0,
    roi_w: Optional[int] = None,
    signer_label: Optional[str] = None,
    show_badge: bool = True,
    role_color: Tuple[int, int, int] = COLOR_CYAN,
) -> np.ndarray:
    """Overlay glowing cyberpunk hand skeletons and upper body tracking lines with ROI offset support."""
    h, w, _ = frame.shape
    annotated = frame.copy()
    eff_w = roi_w if (roi_w is not None and roi_w > 0) else w

    # 1. Upper Body Pose Skeleton
    if plm is not None:
        pose_pts = {}
        for idx in [11, 12, 13, 14, 15, 16]:
            lm = plm[idx] if hasattr(plm, "__getitem__") and idx < len(plm) else getattr(plm, "landmark", None)
            if lm:
                px, py = _lm_px(plm[idx], eff_w, h)
                pose_pts[idx] = (x_offset + px, py)

        for i1, i2 in POSE_CONNECTIONS:
            if i1 in pose_pts and i2 in pose_pts:
                draw_glow_line(annotated, pose_pts[i1], pose_pts[i2], COLOR_NEON_GREEN, thickness=3)
                cv2.circle(annotated, pose_pts[i1], 5, COLOR_NEON_GREEN, -1, cv2.LINE_AA)
                cv2.circle(annotated, pose_pts[i2], 5, COLOR_NEON_GREEN, -1, cv2.LINE_AA)

        # Draw signer role tag above head/shoulder if requested
        if signer_label and len(plm) > 0:
            nx, ny = _lm_px(plm[0], eff_w, h)
            tag_x = max(10, min(w - 140, x_offset + nx - 45))
            tag_y = max(30, min(h - 20, ny - 25))
            cv2.rectangle(annotated, (tag_x, tag_y - 20), (tag_x + 115, tag_y + 4), (15, 15, 25), -1)
            cv2.rectangle(annotated, (tag_x, tag_y - 20), (tag_x + 115, tag_y + 4), role_color, 1)
            cv2.putText(annotated, signer_label, (tag_x + 6, tag_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, role_color, 1, cv2.LINE_AA)

    # 2. Left and Right Hand Glowing Meshes
    hands_detected = 0
    for hand_landmarks, hand_color, label in [(lhm, COLOR_CYAN, "LEFT HAND"), (rhm, COLOR_MAGENTA, "RIGHT HAND")]:
        if hand_landmarks is not None and len(hand_landmarks) >= 21:
            hands_detected += 1
            pts = [(x_offset + _lm_px(lm, eff_w, h)[0], _lm_px(lm, eff_w, h)[1]) for lm in hand_landmarks]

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
            cv2.putText(annotated, f"* {label}", (tag_x + 4, tag_y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_WHITE, 1, cv2.LINE_AA)

    # 3. Hand Detection HUD Alert Badge (optional)
    if show_badge:
        if hands_detected == 0:
            alert_w = min(460, w - 40)
            ax = (w - alert_w) // 2
            ay = 65
            sub = annotated[ay:ay + 34, ax:ax + alert_w]
            dark = np.full(sub.shape, (15, 15, 45), dtype=np.uint8)
            annotated[ay:ay + 34, ax:ax + alert_w] = cv2.addWeighted(sub, 0.3, dark, 0.7, 0)
            cv2.rectangle(annotated, (ax, ay), (ax + alert_w, ay + 34), COLOR_ALERT_RED, 2)
            cv2.putText(annotated, "[!] NO HANDS DETECTED - STEP BACK & LIFT HANDS", (ax + 12, ay + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 100, 255), 1, cv2.LINE_AA)
        else:
            badge_text = f"[{hands_detected}/2 HANDS TRACKED] LEFT (CYAN) | RIGHT (MAGENTA)"
            bx = 20
            by = 65
            bw = 360
            sub = annotated[by:by + 26, bx:bx + bw]
            dark = np.full(sub.shape, (15, 30, 15), dtype=np.uint8)
            annotated[by:by + 26, bx:bx + bw] = cv2.addWeighted(sub, 0.3, dark, 0.7, 0)
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + 26), COLOR_NEON_GREEN, 1)
            cv2.putText(annotated, badge_text, (bx + 8, by + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_NEON_GREEN, 1, cv2.LINE_AA)

    return annotated


def draw_dual_signers(
    frame: np.ndarray,
    left_data: Tuple[Any, Any, Any],
    right_data: Tuple[Any, Any, Any],
    cut_l: int,
    cut_r: int,
    left_role: str = "PATIENT",
    right_role: str = "DOCTOR",
) -> np.ndarray:
    """Simultaneously render cyberpunk tracking skeletons and HUD for two signers in conversation."""
    h, w, _ = frame.shape
    p_l, l_l, r_l = left_data
    p_r, l_r, r_r = right_data

    # Draw left signer (Patient)
    ann = draw_futuristic_hands_and_pose(
        frame, p_l, l_l, r_l,
        x_offset=0, roi_w=cut_l,
        signer_label=f"[{left_role}]",
        show_badge=False,
        role_color=COLOR_CYAN,
    )

    # Draw right signer (Doctor)
    ann = draw_futuristic_hands_and_pose(
        ann, p_r, l_r, r_r,
        x_offset=cut_r, roi_w=w - cut_r,
        signer_label=f"[{right_role}]",
        show_badge=False,
        role_color=COLOR_MAGENTA,
    )

    # Top dual-signer status badge
    badge_text = f"[DUAL SIGNERS TRACKED] {left_role} (CYAN) | {right_role} (MAGENTA)"
    bx = 20
    by = 65
    bw = 420
    sub = ann[by:by + 26, bx:bx + bw]
    dark = np.full(sub.shape, (15, 25, 20), dtype=np.uint8)
    ann[by:by + 26, bx:bx + bw] = cv2.addWeighted(sub, 0.3, dark, 0.7, 0)
    cv2.rectangle(ann, (bx, by), (bx + bw, by + 26), COLOR_NEON_GREEN, 1)
    cv2.putText(ann, badge_text, (bx + 8, by + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_NEON_GREEN, 1, cv2.LINE_AA)

    return ann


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

    # --- TOP SCI-FI STATUS BAR ---
    top_bar_height = 50
    sub_top = frame[0:top_bar_height, 0:w]
    dark_rect = np.full(sub_top.shape, (15, 12, 25), dtype=np.uint8)
    frame[0:top_bar_height, 0:w] = cv2.addWeighted(sub_top, 0.35, dark_rect, 0.65, 0)
    cv2.line(frame, (0, top_bar_height), (w, top_bar_height), COLOR_CYAN, 1, cv2.LINE_AA)

    cv2.putText(frame, "[+]", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_CYAN, 1, cv2.LINE_AA)
    cv2.putText(frame, "ISL NEURAL INTERFACE // SPATIAL-TEMPORAL TRANSFORMER", (45, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_WHITE, 1, cv2.LINE_AA)

    status_text = "[LIVE TRACKING]" if tracking_active else "[STANDBY]"
    status_color = COLOR_NEON_GREEN if tracking_active else (120, 120, 120)
    cv2.putText(frame, status_text, (w - 245, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, status_color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 85, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_YELLOW, 1, cv2.LINE_AA)

    # --- BOTTOM TRANSLATION HUD BANNER ---
    bot_bar_height = 90
    sub_bot = frame[h - bot_bar_height:h, 0:w]
    dark_bot = np.full(sub_bot.shape, (12, 10, 20), dtype=np.uint8)
    frame[h - bot_bar_height:h, 0:w] = cv2.addWeighted(sub_bot, 0.25, dark_bot, 0.75, 0)
    cv2.line(frame, (0, h - bot_bar_height), (w, h - bot_bar_height), COLOR_MAGENTA, 1, cv2.LINE_AA)

    display_pred = current_prediction if current_prediction else "Perform ISL signs in front of the camera..."
    cv2.putText(frame, "LIVE PREDICTION (ENGLISH):", (20, h - bot_bar_height + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_CYAN, 1, cv2.LINE_AA)
    cv2.putText(frame, display_pred, (20, h - bot_bar_height + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

    if hi_text or kn_text:
        cv2.putText(frame, "INDIC OUTPUT: Rendered below (HI / KN)", (w // 2 + 10, h - bot_bar_height + 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 255, 220), 1, cv2.LINE_AA)

    return frame

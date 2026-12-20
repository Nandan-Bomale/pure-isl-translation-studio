import copy
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence


def crop_scale_unisign(motion: np.ndarray, thr: float = 0.3) -> Tuple[np.ndarray, float, Optional[List[float]]]:
    """Normalize body pose (T, N, 3) into [-1, 1] matching ZechengLi19/Uni-Sign datasets.py."""
    result = copy.deepcopy(motion)
    valid_coords = motion[motion[..., 2] > thr][:, :2]
    if len(valid_coords) < 4:
        return np.zeros(motion.shape, dtype=np.float32), 0.0, None
    xmin = float(valid_coords[:, 0].min())
    xmax = float(valid_coords[:, 0].max())
    ymin = float(valid_coords[:, 1].min())
    ymax = float(valid_coords[:, 1].max())
    scale = max(xmax - xmin, ymax - ymin)
    if scale <= 1e-6:
        return np.zeros(motion.shape, dtype=np.float32), 0.0, None
    xs = (xmin + xmax - scale) / 2.0
    ys = (ymin + ymax - scale) / 2.0
    result[..., :2] = (motion[..., :2] - np.array([xs, ys], dtype=np.float32)) / scale
    result[..., :2] = (result[..., :2] - 0.5) * 2.0
    result = np.clip(result, -1.0, 1.0)
    result[result[..., 2] <= thr] = 0.0
    return result.astype(np.float32), float(scale), [xs, ys]


def coco133_to_unisign_parts(
    skeletons: np.ndarray,
    confs: np.ndarray,
    max_length: int = 256,
    is_train: bool = False,
) -> Dict[str, torch.Tensor]:
    """Convert raw COCO-WholeBody 133 keypoints (T, 1, 133, 2) + scores (T, 1, 133) to Uni-Sign parts."""
    duration = len(skeletons)
    if duration > max_length:
        if is_train:
            idx = sorted(np.random.choice(duration, size=max_length, replace=False).tolist())
        else:
            idx = np.linspace(0, duration - 1, max_length).astype(int).tolist()
        skeletons = [skeletons[i] for i in idx]
        confs = [confs[i] for i in idx]

    thr = 0.3
    kps_with_scores: Dict[str, torch.Tensor] = {}
    scale = 0.0
    body_idx = [0] + list(range(3, 11))
    face_idx = list(range(23, 23 + 17))[::2] + list(range(83, 83 + 8)) + [53]

    for part in ["body", "left", "right", "face_all"]:
        kps = []
        confidences = []
        for sk, cf in zip(skeletons, confs):
            sk0 = sk[0] if sk.ndim == 3 else sk
            cf0 = cf[0] if cf.ndim == 2 else cf
            if part == "body":
                pt = sk0[body_idx, :2]
                c = cf0[body_idx]
            elif part == "left":
                pt = sk0[91:112, :2] - sk0[91:92, :2]
                c = cf0[91:112]
            elif part == "right":
                pt = sk0[112:133, :2] - sk0[112:113, :2]
                c = cf0[112:133]
            elif part == "face_all":
                pt = sk0[face_idx, :2]
                pt = pt - pt[-1:, :]
                c = cf0[face_idx]
            kps.append(pt)
            confidences.append(c)

        kps_arr = np.stack(kps, axis=0).astype(np.float32)
        conf_arr = np.stack(confidences, axis=0).astype(np.float32)

        if part == "body":
            result, scale, _ = crop_scale_unisign(np.concatenate([kps_arr, conf_arr[..., None]], axis=-1), thr)
        else:
            result = np.concatenate([kps_arr, conf_arr[..., None]], axis=-1)
            if scale <= 1e-6:
                result = np.zeros(result.shape, dtype=np.float32)
            else:
                result[..., :2] = np.clip(result[..., :2] / scale, -1.0, 1.0)
                result[result[..., 2] <= thr] = 0.0
        kps_with_scores[part] = torch.from_numpy(result.astype(np.float32))

    return kps_with_scores


def _norm_unisign_hand(h_xy: np.ndarray, h_vis: np.ndarray, scale: float, conf_vals: Optional[np.ndarray] = None) -> np.ndarray:
    """Normalize (T, 21, 2) hand joints relative to wrist and scale into [-1, 1]."""
    rel = h_xy - h_xy[:, 0:1, :]
    if conf_vals is not None:
        conf = np.where(h_vis[:, None], np.clip(conf_vals, 0.35, 1.0), 0.0)
    else:
        conf = np.repeat(np.where(h_vis[:, None], 0.9, 0.0), 21, axis=1)
    out = np.concatenate([rel, conf[..., None]], axis=-1).astype(np.float32)
    if scale <= 1e-6:
        return np.zeros_like(out)
    out[..., :2] = np.clip(out[..., :2] / scale, -1.0, 1.0)
    out[out[..., 2] <= 0.3] = 0.0
    return out


def npy300_to_unisign_parts(
    arr_300: np.ndarray,
    max_length: int = 80,
    is_train: bool = False,
) -> Dict[str, torch.Tensor]:
    """Convert pre-extracted MediaPipe (T, 300) = (T, 75, 4) pose+hands sequence to Uni-Sign 4-part dict."""
    pts = np.asarray(arr_300, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 300 or len(pts) == 0:
        return {
            "body": torch.zeros((1, 9, 3), dtype=torch.float32),
            "left": torch.zeros((1, 21, 3), dtype=torch.float32),
            "right": torch.zeros((1, 21, 3), dtype=torch.float32),
            "face_all": torch.zeros((1, 18, 3), dtype=torch.float32),
        }
    pts = pts[:, :300].reshape(len(pts), 75, 4)
    t_len = len(pts)
    if is_train and t_len > 12:
        target_t = int(round(min(max_length, max(8, (t_len // 2) * float(np.random.uniform(0.84, 1.16))))))
    else:
        target_t = min(max_length, max(6, t_len // 2 if t_len > max_length else t_len))
    if target_t != t_len:
        idx = np.linspace(0, t_len - 1, target_t).round().astype(int)
        pts = pts[idx]
        t_len = target_t

    pose_xy, pose_cf = pts[:, :33, :2].copy(), pts[:, :33, 3]
    lh_xy, lh_cf = pts[:, 33:54, :2].copy(), pts[:, 33:54, 3]
    rh_xy, rh_cf = pts[:, 54:75, :2].copy(), pts[:, 54:75, 3]

    if is_train:
        ar = float(np.random.uniform(0.85, 1.18))
        pose_xy[..., 0] *= ar
        lh_xy[..., 0] *= ar
        rh_xy[..., 0] *= ar

    body_idx = [0, 7, 8, 11, 12, 13, 14, 15, 16]
    b_motion = np.concatenate([pose_xy[:, body_idx, :2], pose_cf[:, body_idx, None]], axis=-1)
    body_norm, scale, _ = crop_scale_unisign(b_motion, thr=0.3)

    vis_lh = (np.abs(lh_xy).sum(axis=(1, 2)) > 1e-4) & (lh_cf.mean(axis=1) > 0.25)
    vis_rh = (np.abs(rh_xy).sum(axis=(1, 2)) > 1e-4) & (rh_cf.mean(axis=1) > 0.25)
    left_norm = _norm_unisign_hand(lh_xy, vis_lh, scale, lh_cf)
    right_norm = _norm_unisign_hand(rh_xy, vis_rh, scale, rh_cf)
    face_out = np.zeros((t_len, 18, 3), dtype=np.float32)

    return {
        "body": torch.from_numpy(body_norm),
        "left": torch.from_numpy(left_norm),
        "right": torch.from_numpy(right_norm),
        "face_all": torch.from_numpy(face_out),
    }


def mediapipe542_to_unisign_parts(
    k_542: np.ndarray,
    max_length: int = 256,
    is_train: bool = False,
    speed_jitter: bool = False,
    noise_std: float = 0.0,
    face_dropout: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Convert our 542-d MediaPipe Stream-K sequence (T, 542) to Uni-Sign 4-part pose dict.

    Maps:
      - body (T, 9, 3): [nose, L_ear, R_ear, L_sh, R_sh, L_elb, R_elb, L_wri, R_wri]
      - left (T, 21, 3): wrist-centered left hand keypoints
      - right (T, 21, 3): wrist-centered right hand keypoints
      - face_all (T, 18, 3): 9 jawline + 8 outer lips + nose center (masked if face absent)
    """
    k = np.asarray(k_542, dtype=np.float32)
    t_len = len(k)
    if t_len == 0:
        return {
            "body": torch.zeros((1, 9, 3), dtype=torch.float32),
            "left": torch.zeros((1, 21, 3), dtype=torch.float32),
            "right": torch.zeros((1, 21, 3), dtype=torch.float32),
            "face_all": torch.zeros((1, 18, 3), dtype=torch.float32),
        }

    # Optional temporal speed augmentation during training
    if speed_jitter and t_len >= 8:
        factor = float(np.random.uniform(0.86, 1.16))
        new_t = max(6, min(max_length, int(round(t_len * factor))))
        if new_t != t_len:
            old_grid = np.linspace(0.0, 1.0, t_len)
            new_grid = np.linspace(0.0, 1.0, new_t)
            k_rs = np.zeros((new_t, k.shape[1]), dtype=np.float32)
            for d in range(270):
                k_rs[:, d] = np.interp(new_grid, old_grid, k[:, d])
            if k.shape[1] >= 542:
                k_rs[:, 540] = (np.interp(new_grid, old_grid, k[:, 540]) >= 0.5).astype(np.float32)
                k_rs[:, 541] = (np.interp(new_grid, old_grid, k[:, 541]) >= 0.5).astype(np.float32)
            k = k_rs
            t_len = new_t

    if t_len > max_length:
        if is_train:
            idx = sorted(np.random.choice(t_len, size=max_length, replace=False).tolist())
        else:
            idx = np.linspace(0, t_len - 1, max_length).astype(int).tolist()
        k = k[idx]
        t_len = len(k)

    pose = k[:, 0:27].reshape(t_len, 9, 3)[..., :2].copy()
    lh = k[:, 27:90].reshape(t_len, 21, 3)[..., :2].copy()
    rh = k[:, 90:153].reshape(t_len, 21, 3)[..., :2].copy()
    face = k[:, 153:270].reshape(t_len, 39, 3)[..., :2].copy()

    if noise_std > 0.0:
        pose += np.random.normal(0.0, noise_std, size=pose.shape).astype(np.float32)
        lh += np.random.normal(0.0, noise_std * 0.6, size=lh.shape).astype(np.float32)
        rh += np.random.normal(0.0, noise_std * 0.6, size=rh.shape).astype(np.float32)

    vis_lh = (k[:, 540] > 0.5) if k.shape[1] >= 542 else (np.abs(lh).sum(axis=(1, 2)) > 1e-4)
    vis_rh = (k[:, 541] > 0.5) if k.shape[1] >= 542 else (np.abs(rh).sum(axis=(1, 2)) > 1e-4)
    face_present = np.abs(face).sum(axis=(1, 2)) > 1e-4

    # Construct Uni-Sign 9-point upper body: [nose, L_ear, R_ear, L_sh, R_sh, L_elb, R_elb, L_wri, R_wri]
    body_xy = np.zeros((t_len, 9, 2), dtype=np.float32)
    body_conf = np.zeros((t_len, 9), dtype=np.float32)

    nose = pose[:, 0]
    body_xy[:, 0] = nose
    body_xy[:, 3] = pose[:, 1]  # L_sh
    body_xy[:, 4] = pose[:, 2]  # R_sh
    body_xy[:, 5] = pose[:, 3]  # L_elb
    body_xy[:, 6] = pose[:, 4]  # R_elb
    body_xy[:, 7] = pose[:, 5]  # L_wri
    body_xy[:, 8] = pose[:, 6]  # R_wri

    # Left & Right ear approximations from outer eye corners (face[36]=MP 263 left, face[31]=MP 33 right) or nose offset
    l_ear_est = np.where(
        face_present[:, None],
        face[:, 36] + (face[:, 36] - nose) * 0.45,
        nose + np.array([0.16, 0.02], dtype=np.float32),
    )
    r_ear_est = np.where(
        face_present[:, None],
        face[:, 31] + (face[:, 31] - nose) * 0.45,
        nose + np.array([-0.16, 0.02], dtype=np.float32),
    )
    body_xy[:, 1] = l_ear_est
    body_xy[:, 2] = r_ear_est

    for j in range(9):
        if j in (1, 2):
            valid_j = np.abs(nose).sum(axis=-1) > 1e-4
        else:
            valid_j = np.abs(body_xy[:, j]).sum(axis=-1) > 1e-4
        body_conf[:, j] = np.where(valid_j, 0.9, 0.0)

    body_motion = np.concatenate([body_xy, body_conf[..., None]], axis=-1)
    body_norm, scale, _ = crop_scale_unisign(body_motion, thr=0.3)

    left_norm = _norm_unisign_hand(lh, vis_lh, scale)
    right_norm = _norm_unisign_hand(rh, vis_rh, scale)

    # Face (18 joints: 9 jawline + 8 mouth lips + 1 nose center)
    face_xy = np.zeros((t_len, 18, 2), dtype=np.float32)
    face_conf = np.zeros((t_len, 18), dtype=np.float32)
    use_face = face_present.any() and (face_dropout <= 0.0 or float(np.random.rand()) > face_dropout)
    if use_face:
        lip_sel = [0, 2, 5, 8, 10, 12, 16, 18]  # 8-point outer lip ring from FACE_LIPS
        face_xy[:, 9:17] = face[:, lip_sel] - nose[:, None, :]
        chin = face[:, 5] + np.array([0.0, 0.14], dtype=np.float32)
        # Interpolate 9 jawline points from r_ear -> chin -> l_ear
        t_vals = np.linspace(0.0, 1.0, 5, dtype=np.float32)[:, None]
        for k_idx in range(5):
            # right ear (idx 0) -> chin (idx 4)
            face_xy[:, k_idx] = (1.0 - t_vals[k_idx]) * r_ear_est + t_vals[k_idx] * chin - nose
        for k_idx in range(1, 5):
            # chin (idx 4) -> left ear (idx 8)
            face_xy[:, 4 + k_idx] = (1.0 - t_vals[k_idx]) * chin + t_vals[k_idx] * l_ear_est - nose
        face_xy[:, 17] = 0.0  # nose centered at itself
        face_conf[face_present, :] = 0.9

    face_out = np.concatenate([face_xy, face_conf[..., None]], axis=-1).astype(np.float32)
    if scale <= 1e-6:
        face_out = np.zeros_like(face_out)
    else:
        face_out[..., :2] = np.clip(face_out[..., :2] / scale, -1.0, 1.0)
        face_out[face_out[..., 2] <= 0.3] = 0.0

    return {
        "body": torch.from_numpy(body_norm),
        "left": torch.from_numpy(left_norm),
        "right": torch.from_numpy(right_norm),
        "face_all": torch.from_numpy(face_out),
    }


def collate_unisign_batch(
    batch: List[Tuple[str, Dict[str, torch.Tensor], str]],
) -> Tuple[Dict[str, object], Dict[str, List[str]]]:
    """Collate list of (clip_id, pose_parts_dict, text) into Uni-Sign (src_input, tgt_input)."""
    src_input: Dict[str, object] = {}
    name_batch = [b[0] for b in batch]
    pose_tmp = [b[1] for b in batch]
    tgt_batch = [b[2] for b in batch]

    lengths = torch.LongTensor([len(p["body"]) for p in pose_tmp])
    max_len = int(lengths.max().item())

    for key in ["body", "left", "right", "face_all"]:
        padded = [
            torch.cat(
                (p[key], p[key][-1:].expand(max_len - len(p[key]), -1, -1)),
                dim=0,
            )
            for p in pose_tmp
        ]
        src_input[key] = torch.stack(padded, dim=0)

    mask_gen = [torch.ones(int(l), dtype=torch.long) for l in lengths]
    src_input["attention_mask"] = pad_sequence(mask_gen, padding_value=0, batch_first=True)
    src_input["name_batch"] = name_batch
    src_input["src_length_batch"] = lengths

    return src_input, {"gt_sentence": tgt_batch}

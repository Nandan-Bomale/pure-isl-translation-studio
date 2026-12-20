import numpy as np
import torch

from src.features.keypoints import KeypointExtractor, letterbox_square, unpad_landmarks
from src.models.encoder import align_streams_temporally
from src.models.sign_classifier import enrich_stream_k_with_handshape
from src.train.train_classifier import mirror_skeleton_sequence


def test_letterbox_square_preserves_aspect():
    img_16_9 = np.zeros((1080, 1920, 3), dtype=np.uint8)
    canvas, pad_info = letterbox_square(img_16_9, 512)
    assert canvas.shape == (512, 512, 3)

    class Pt:
        def __init__(self, x, y, z):
            self.x, self.y, self.z, self.visibility = x, y, z, 1.0

    # A horizontal span of 0.2 width and equal physical pixel height (0.2 * 16/9)
    raw = [Pt(0.5, 0.5, 0.0), Pt(0.7, 0.5 + 0.2 * (9.0 / 16.0) * (16.0 / 9.0), 0.0)]
    unpadded = unpad_landmarks(raw, pad_info)
    dx = abs(unpadded[1].x - unpadded[0].x)
    dy = abs(unpadded[1].y - unpadded[0].y)
    # In isotropic pixel units, dx and dy scale equally without 1.78x vertical stretch!
    assert abs(dx - 0.2) < 1e-3
    assert dy > dx


def test_resample_coords_by_time_fps_invariant():
    t_5fps = np.linspace(0.0, 2.0, 11)
    t_30fps = np.linspace(0.0, 2.0, 61)
    c_5 = np.random.randn(11, 270).astype(np.float32)
    v_5 = np.ones((11, 2), dtype=np.float32)
    c_30 = np.random.randn(61, 270).astype(np.float32)
    v_30 = np.ones((61, 2), dtype=np.float32)

    out5, _ = KeypointExtractor.resample_coords_by_time(c_5, v_5, t_5fps, target_fps=12.5, trim_idle=False)
    out30, _ = KeypointExtractor.resample_coords_by_time(c_30, v_30, t_30fps, target_fps=12.5, trim_idle=False)
    assert len(out5) == len(out30) == 26


def test_align_streams_temporally_no_truncation():
    v = torch.randn(2, 5, 128)
    k = torch.randn(2, 18, 128)
    mask = torch.ones(2, 18, dtype=torch.bool)
    aligned, m_out = align_streams_temporally([v, k], mask=mask)
    assert aligned[0].shape == (2, 18, 128)
    assert aligned[1].shape == (2, 18, 128)
    assert m_out.shape == (2, 18)


def test_enrich_stream_k_and_mirror_involution():
    raw = np.random.randn(16, 542).astype(np.float32)
    raw[:, 540:542] = 1.0
    m1 = mirror_skeleton_sequence(raw)
    m2 = mirror_skeleton_sequence(m1)
    assert np.allclose(m2[:, :270], raw[:, :270], atol=1e-5)

    t = torch.from_numpy(raw).unsqueeze(0)
    enriched = enrich_stream_k_with_handshape(t)
    assert enriched.shape == (1, 16, 838)


def test_crop_active_signer_frames_picks_moving_half():
    # Create synthetic dual-signer frames (width 200, height 100) where only right half moves
    frames = []
    for i in range(6):
        f = np.zeros((100, 200, 3), dtype=np.uint8)
        f[20:80, 120 + (i % 2) * 30:140 + (i % 2) * 30, :] = 255
        frames.append(f)
    cropped = KeypointExtractor._crop_active_signer_frames(frames)
    assert len(cropped) == 6
    assert cropped[0].shape == (100, 200 - int(0.46 * 200), 3)
    # Moving patch on the right stays inside the cropped ROI
    assert cropped[0].max() == 255 and cropped[1].max() == 255

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import ConvStem, PositionalEncoding, TemporalTransformerEncoder, align_streams_temporally
from .fusion import build_fusion


class AttentionPool1d(nn.Module):
    """Learnable attention pooling over temporal sequence steps."""

    def __init__(self, d_model: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.attn(x).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e4)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        return (x * weights).sum(dim=1)


def enrich_stream_k_with_handshape(k: torch.Tensor) -> torch.Tensor:
    """Append wrist-centered handshape (126-d), relational cues (26-d), finger curls & spreads (18-d), and hand acceleration (126-d) -> 838-d."""
    b, t, _ = k.shape
    pose = k[:, :, 0:27].view(b, t, 9, 3)
    lh = k[:, :, 27:90].view(b, t, 21, 3)
    rh = k[:, :, 90:153].view(b, t, 21, 3)
    lh_vel = k[:, :, 297:360]  # (B, T, 63)
    rh_vel = k[:, :, 360:423]  # (B, T, 63)
    lh_vis = k[:, :, 540:541].unsqueeze(-1)  # (B, T, 1, 1)
    rh_vis = k[:, :, 541:542].unsqueeze(-1)

    # 1. Wrist-centered palm-scaled finger shape (63 + 63 = 126-d) with tighter floor (0.025)
    lh_rel = lh - lh[:, :, 0:1, :]
    lh_palm = torch.norm(lh_rel[:, :, 9:10, :2], dim=-1, keepdim=True).clamp(min=0.025)
    lh_rel = (lh_rel / lh_palm) * lh_vis

    rh_rel = rh - rh[:, :, 0:1, :]
    rh_palm = torch.norm(rh_rel[:, :, 9:10, :2], dim=-1, keepdim=True).clamp(min=0.025)
    rh_rel = (rh_rel / rh_palm) * rh_vis

    # 2. Relational hand-to-nose/body & wrist depth cues (26-d)
    nose_xy = pose[:, :, 0:1, :2]
    key_joints = [0, 4, 8, 12]
    lh_to_nose = (lh[:, :, key_joints, :2] - nose_xy) * lh_vis
    rh_to_nose = (rh[:, :, key_joints, :2] - nose_xy) * rh_vis
    lh_nose_d = torch.norm(lh_to_nose[:, :, 1:, :], dim=-1)
    rh_nose_d = torch.norm(rh_to_nose[:, :, 1:, :], dim=-1)

    wrist_depth = pose[:, :, 5:7, 2]
    both_vis = (lh_vis.squeeze(-1) * rh_vis.squeeze(-1))
    inter_wrist = torch.norm(lh[:, :, 0, :2] - rh[:, :, 0, :2], dim=-1, keepdim=True) * both_vis
    inter_index = torch.norm(lh[:, :, 8, :2] - rh[:, :, 8, :2], dim=-1, keepdim=True) * both_vis

    rel_feats = torch.cat([
        lh_to_nose.view(b, t, 8),
        rh_to_nose.view(b, t, 8),
        lh_nose_d,
        rh_nose_d,
        wrist_depth,
        inter_wrist,
        inter_index,
    ], dim=-1)  # 26-d

    # 3. Finger extension/curl ratios (10-d) + adjacent fingertip spreads (8-d) -> 18-d
    tips = [4, 8, 12, 16, 20]
    lh_curl = torch.norm(lh_rel[:, :, tips, :2], dim=-1)  # (B, T, 5)
    rh_curl = torch.norm(rh_rel[:, :, tips, :2], dim=-1)  # (B, T, 5)
    lh_spread = torch.norm(lh_rel[:, :, tips[:-1], :2] - lh_rel[:, :, tips[1:], :2], dim=-1)  # (B, T, 4)
    rh_spread = torch.norm(rh_rel[:, :, tips[:-1], :2] - rh_rel[:, :, tips[1:], :2], dim=-1)  # (B, T, 4)

    # 4. Second-order hand acceleration cues (126-d)
    hand_vel = torch.cat([lh_vel, rh_vel], dim=-1)  # (B, T, 126)
    hand_acc = torch.zeros_like(hand_vel)
    if t > 1:
        hand_acc[:, 1:, :] = hand_vel[:, 1:, :] - hand_vel[:, :-1, :]

    return torch.cat([
        k,
        lh_rel.view(b, t, 63),
        rh_rel.view(b, t, 63),
        rel_feats,
        lh_curl,
        rh_curl,
        lh_spread,
        rh_spread,
        hand_acc,
    ], dim=-1)  # 838-d


class SignActionClassifier(nn.Module):
    """High-accuracy Hybrid BiGRU + Temporal Transformer classifier with Cosine Prototypes."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        class_names: List[str],
        stream_dims: Optional[Dict[str, int]] = None,
        stem_strides: Optional[Dict[str, int]] = None,
        proj_dim: int = 256,
    ):
        super().__init__()
        self.cfg = cfg
        self.class_names = list(class_names)
        self.num_classes = len(self.class_names)

        d_model = cfg["model"].get("d_model", 256)
        self.streams = cfg["model"]["streams"]
        fusion_type = cfg["model"].get("fusion", "concat")
        dropout = cfg["model"].get("dropout", 0.2)

        if stream_dims is None:
            stream_dims = {"V": 768, "H": 768, "K": 838}
        self.stream_dims = {k: stream_dims[k] for k in self.streams}

        if stem_strides is None:
            stem_strides = {"V": 1, "H": 2, "K": 2}
        self.stem_strides = {k: stem_strides.get(k, 1) for k in self.streams}

        self.proj = nn.ModuleDict({
            k: nn.Sequential(
                nn.LayerNorm(self.stream_dims[k]),
                nn.Linear(self.stream_dims[k], d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            for k in self.streams
        })

        self.stem = nn.ModuleDict({
            k: ConvStem(d_model, stride_total=self.stem_strides[k])
            for k in self.streams
        })

        self.fuse = build_fusion(
            fusion_type=fusion_type,
            d_model=d_model,
            num_streams=len(self.streams),
            dropout=dropout,
        )

        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.gru_norm = nn.LayerNorm(d_model)

        self.pos = PositionalEncoding(d_model)
        self.temporal = TemporalTransformerEncoder(
            d_model=d_model,
            layers=cfg["model"].get("layers", 3),
            heads=cfg["model"].get("heads", 8),
            ff_dim=cfg["model"].get("ff", 1024),
            dropout=dropout,
        )

        self.attn_pool = AttentionPool1d(d_model)
        self.embed_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.prototypes = nn.Parameter(torch.randn(self.num_classes, proj_dim) * 0.02)
        self.logit_scale = nn.Parameter(torch.ones([]) * float(np.log(16.0)))

    def encode_sequence(
        self,
        feats: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        projected = []
        for k in self.streams:
            x_k = feats[k]
            if k == "K" and x_k.size(-1) == 542 and self.stream_dims[k] == 838:
                x_k = enrich_stream_k_with_handshape(x_k)
            x_k = self.proj[k](x_k)
            x_k = self.stem[k](x_k)
            projected.append(x_k)

        aligned, aligned_mask = align_streams_temporally(projected, mask=mask)

        fused = self.fuse(aligned)
        gru_out, _ = self.gru(fused)
        x = self.gru_norm(fused + gru_out)
        x = self.pos(x)
        x = self.temporal(x, mask=aligned_mask)

        attn_feat = self.attn_pool(x, aligned_mask)
        masked_x = x.masked_fill(~aligned_mask.unsqueeze(-1), -1e4)
        max_feat = masked_x.max(dim=1).values
        pooled = torch.cat([attn_feat, max_feat], dim=-1)

        emb = self.embed_head(pooled)
        return F.normalize(emb, p=2, dim=-1)

    def forward(
        self,
        feats: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.1,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        z = self.encode_sequence(feats, mask)
        proto = F.normalize(self.prototypes, p=2, dim=-1)
        scale = torch.clamp(self.logit_scale.exp(), max=40.0)
        logits = scale * torch.matmul(z, proto.t())

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
        return logits, loss

    @torch.no_grad()
    def predict(
        self,
        feats: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        top_k: int = 3,
    ) -> List[Tuple[str, float]]:
        logits, _ = self.forward(feats, mask=mask)
        probs = F.softmax(logits[0], dim=-1)
        vals, idxs = torch.topk(probs, k=min(top_k, self.num_classes))
        return [(self.class_names[int(i)], float(v)) for v, i in zip(vals, idxs)]

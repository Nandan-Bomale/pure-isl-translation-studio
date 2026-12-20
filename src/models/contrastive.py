from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder import ConvStem, PositionalEncoding, TemporalTransformerEncoder, align_streams_temporally
from .fusion import build_fusion


class ContrastiveSignModel(nn.Module):
    """SignCLIP: Contrastive multi-stream spatial-temporal Transformer with attention pooling & MoCo negative queue."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        stream_dims: Optional[Dict[str, int]] = None,
        stem_strides: Optional[Dict[str, int]] = None,
        proj_dim: int = 256,
        text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        queue_size: int = 512,
    ):
        super().__init__()
        self.cfg = cfg
        d_model = cfg["model"]["d_model"]
        self.streams = cfg["model"]["streams"]
        fusion_type = cfg["model"].get("fusion", "concat")
        dropout = cfg["model"].get("dropout", 0.1)

        if stream_dims is None:
            stream_dims = {"V": 768, "H": 768, "K": 542}
        self.stream_dims = {k: stream_dims[k] for k in self.streams}

        if stem_strides is None:
            stem_strides = {"V": 1, "H": 2, "K": 2}
        self.stem_strides = {k: stem_strides.get(k, 1) for k in self.streams}

        self.proj = nn.ModuleDict({
            k: nn.Sequential(
                nn.LayerNorm(self.stream_dims[k]),
                nn.Linear(self.stream_dims[k], d_model)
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
            dropout=dropout
        )

        self.pos = PositionalEncoding(d_model)
        self.temporal = TemporalTransformerEncoder(
            d_model=d_model,
            layers=cfg["model"].get("layers", 6),
            heads=cfg["model"].get("heads", 8),
            ff_dim=cfg["model"].get("ff", 2048),
            dropout=dropout
        )

        self.pool_attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

        self.video_head = nn.Sequential(
            nn.Linear(d_model, proj_dim),
            nn.LayerNorm(proj_dim)
        )

        from sentence_transformers import SentenceTransformer
        self.text_encoder = SentenceTransformer(text_model_name)
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        self.text_dim = self.text_encoder.get_sentence_embedding_dimension()

        self.text_head = nn.Sequential(
            nn.Linear(self.text_dim, proj_dim),
            nn.LayerNorm(proj_dim)
        )

        self.logit_scale = nn.Parameter(torch.ones([]) * float(np.log(1 / 0.07)))

        # MoCo negative memory bank for small-batch GPU training
        self.queue_size = queue_size
        self.register_buffer("text_queue", F.normalize(torch.randn(queue_size, proj_dim), p=2, dim=-1))
        self.register_buffer("video_queue", F.normalize(torch.randn(queue_size, proj_dim), p=2, dim=-1))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("queue_filled", torch.zeros(1, dtype=torch.bool))

    @torch.no_grad()
    def _dequeue_and_enqueue(self, z_v: torch.Tensor, z_t: torch.Tensor):
        b = z_v.size(0)
        if b > self.queue_size:
            return
        ptr = int(self.queue_ptr.item())
        end = ptr + b
        if end <= self.queue_size:
            self.video_queue[ptr:end] = z_v.detach()
            self.text_queue[ptr:end] = z_t.detach()
        else:
            rem = self.queue_size - ptr
            self.video_queue[ptr:] = z_v[:rem].detach()
            self.text_queue[ptr:] = z_t[:rem].detach()
            self.video_queue[:b - rem] = z_v[rem:].detach()
            self.text_queue[:b - rem] = z_t[rem:].detach()
            self.queue_filled[0] = True
        self.queue_ptr[0] = end % self.queue_size

    def encode_video(
        self,
        feats: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Encode video features into normalized L2 projection vector without truncating longer streams."""
        projected = []
        for k in self.streams:
            x_k = feats[k]
            x_k = self.proj[k](x_k)
            x_k = self.stem[k](x_k)
            projected.append(x_k)

        aligned, aligned_mask = align_streams_temporally(projected, mask=mask)
        fused = self.fuse(aligned)

        x = self.pos(fused)
        x = self.temporal(x, mask=aligned_mask)

        # Learned attention pooling preserves salient temporal keyframes
        scores = self.pool_attn(x).squeeze(-1).masked_fill(~aligned_mask, -1e4)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (x * weights).sum(dim=1)

        z_v = self.video_head(pooled)
        return F.normalize(z_v, p=2, dim=-1)

    def encode_text(self, texts: List[str], device: torch.device) -> torch.Tensor:
        """Encode sentence strings into normalized L2 projection vector."""
        with torch.no_grad():
            text_embeds = self.text_encoder.encode(
                texts,
                convert_to_tensor=True,
                show_progress_bar=False,
                device=device
            )
        z_t = self.text_head(text_embeds)
        return F.normalize(z_t, p=2, dim=-1)

    def forward(
        self,
        feats: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor],
        texts: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute symmetric InfoNCE loss enhanced with historical negative queue."""
        device = feats[self.streams[0]].device
        z_v = self.encode_video(feats, mask)
        z_t = self.encode_text(texts, device)

        logit_scale = torch.clamp(self.logit_scale.exp(), max=100.0)
        b = z_v.size(0)
        labels = torch.arange(b, device=device)

        logits_per_video_batch = logit_scale * torch.matmul(z_v, z_t.t())
        logits_per_text_batch = logits_per_video_batch.t()

        if self.training and (self.queue_filled.item() or int(self.queue_ptr.item()) >= b):
            valid_q = self.queue_size if self.queue_filled.item() else int(self.queue_ptr.item())
            t_neg = self.text_queue[:valid_q]
            v_neg = self.video_queue[:valid_q]
            logits_v_q = logit_scale * torch.matmul(z_v, t_neg.t())
            logits_t_q = logit_scale * torch.matmul(z_t, v_neg.t())
            loss_v = F.cross_entropy(torch.cat([logits_per_video_batch, logits_v_q], dim=1), labels)
            loss_t = F.cross_entropy(torch.cat([logits_per_text_batch, logits_t_q], dim=1), labels)
        else:
            loss_v = F.cross_entropy(logits_per_video_batch, labels)
            loss_t = F.cross_entropy(logits_per_text_batch, labels)

        if self.training:
            self._dequeue_and_enqueue(z_v, z_t)

        total_loss = (loss_v + loss_t) / 2.0
        return total_loss, logits_per_video_batch, logits_per_text_batch

    def get_encoder_state_dict(self) -> Dict[str, torch.Tensor]:
        """Extract encoder weights matching SignTranslator keys."""
        state = {}
        for k, v in self.state_dict().items():
            if any(k.startswith(prefix) for prefix in ["proj.", "stem.", "fuse.", "pos.", "temporal."]):
                state[k] = v.cpu().clone()
        return state

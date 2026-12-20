import math
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvStem(nn.Module):
    """Temporal convolutional stem to adjust temporal rate of stream sequences."""

    def __init__(self, d_model: int, stride_total: int = 4):
        super().__init__()
        self.stride_total = stride_total
        if stride_total == 1:
            self.net = nn.Identity()
        elif stride_total == 4:
            self.net = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
                nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
            )
        elif stride_total == 2:
            self.net = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
            )
        else:
            raise ValueError(f"Unsupported total stride: {stride_total}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.net, nn.Identity):
            return x
        x = x.transpose(1, 2)
        x = self.net(x)
        return x.transpose(1, 2)


def align_streams_temporally(
    projected: List[torch.Tensor],
    mask: Optional[torch.Tensor] = None,
    per_stream_masks: Optional[List[torch.Tensor]] = None,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Synchronize multi-stream tensors WITHOUT truncating longer streams down to VideoMAE length.

    Interpolates lower-rate streams (e.g. VideoMAE V at T_V=3..7) up to the highest-resolution
    valid stream timeline T_target, preserving 100% of K/H temporal dynamics.
    """
    t_lengths = [x.size(1) for x in projected]
    target_t = max(t_lengths)

    aligned: List[torch.Tensor] = []
    for x in projected:
        if x.size(1) == target_t:
            aligned.append(x)
        elif x.size(1) == 1:
            aligned.append(x.expand(-1, target_t, -1))
        else:
            # Linear temporal interpolation preserves full sign timeline instead of chopping [:min_t]
            x_up = F.interpolate(
                x.transpose(1, 2), size=target_t, mode="linear", align_corners=False
            ).transpose(1, 2)
            aligned.append(x_up)

    if per_stream_masks is not None and len(per_stream_masks) > 0:
        # Take longest available mask or interpolate ref mask to target_t
        best_m = max(per_stream_masks, key=lambda m: m.size(1))
        mask = best_m

    if mask is not None:
        if mask.size(1) != target_t:
            aligned_mask = (
                F.adaptive_max_pool1d(mask.float().unsqueeze(1), target_t).squeeze(1) > 0.5
            )
        else:
            aligned_mask = mask
        empty_rows = ~aligned_mask.any(dim=1)
        if empty_rows.any():
            aligned_mask = aligned_mask.clone()
            aligned_mask[empty_rows, 0] = True
    else:
        b = projected[0].size(0)
        aligned_mask = torch.ones((b, target_t), dtype=torch.bool, device=projected[0].device)

    return aligned, aligned_mask


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequences."""

    def __init__(self, d_model: int, max_len: int = 1200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class TemporalTransformerEncoder(nn.Module):
    """Pre-norm temporal Transformer encoder."""

    def __init__(
        self,
        d_model: int = 512,
        layers: int = 6,
        heads: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        key_padding_mask = (~mask) if mask is not None else None
        out = self.encoder(x, src_key_padding_mask=key_padding_mask)
        return self.norm(out)


class TemporalPerceiverResampler(nn.Module):
    """Cross-attention Perceiver resampler compressing arbitrary visual sequences into fixed rich LM prefix tokens."""

    def __init__(self, d_model: int = 512, num_latents: int = 24, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_latents = num_latents
        self.latents = nn.Parameter(torch.randn(1, num_latents, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        b = x.size(0)
        q = self.latents.expand(b, -1, -1)
        key_padding_mask = (~mask) if mask is not None else None
        attn_out, _ = self.cross_attn(q, x, x, key_padding_mask=key_padding_mask)
        q = self.norm1(q + attn_out)
        q = self.norm2(q + self.ff(q))
        out_mask = torch.ones((b, self.num_latents), dtype=torch.bool, device=x.device)
        return q, out_mask

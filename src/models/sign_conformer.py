import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sign_classifier import enrich_stream_k_with_handshape
from .encoder import PositionalEncoding


class DepthwiseConvModule(nn.Module):
    """Conformer Depthwise Separable Temporal Conv block (padding-safe via LayerNorm + mask)."""

    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * 2)  # GLU gate
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=kernel_size // 2, groups=d_model
        )
        self.post_norm = nn.LayerNorm(d_model)
        self.act = nn.SiLU()
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm(x)
        h = F.glu(self.pw1(h), dim=-1)
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(dtype=h.dtype)
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = self.act(self.post_norm(h))
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(dtype=h.dtype)
        return x + self.drop(self.pw2(h))


class ConformerBlock(nn.Module):
    """Macaron-style Conformer block: 0.5*FFN -> MHSA -> DepthwiseConv -> 0.5*FFN + LayerNorm."""

    def __init__(self, d_model: int = 384, nhead: int = 8, ff_dim: int = 1024, kernel_size: int = 7, dropout: float = 0.15):
        super().__init__()
        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = DepthwiseConvModule(d_model, kernel_size=kernel_size, dropout=dropout)
        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        h = self.attn_norm(x)
        kpm = (~mask) if mask is not None else None
        attn_out, _ = self.attn(h, h, h, key_padding_mask=kpm)
        x = x + self.attn_drop(attn_out)
        x = self.conv(x, mask=mask)
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        out = self.final_norm(x)
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(dtype=out.dtype)
        return out


class SignConformerEncoder(nn.Module):
    """SignBERT-compatible 838-d kinematic Conformer Encoder with 2x temporal downsampling for CTC + SLT."""

    def __init__(
        self,
        in_dim: int = 542,
        d_model: int = 384,
        layers: int = 6,
        nhead: int = 8,
        ff_dim: int = 1024,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        raw_dim = 838 if in_dim == 542 else in_dim
        self.input_norm = nn.LayerNorm(raw_dim)
        self.proj = nn.Sequential(
            nn.Linear(raw_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Temporal Conv1d stem: downsample 12.5 Hz -> 6.25 Hz cleanly while preserving boundary receptive field
        self.stem = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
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
        self.pos = PositionalEncoding(d_model, max_len=600)
        self.blocks = nn.ModuleList([
            ConformerBlock(d_model=d_model, nhead=nhead, ff_dim=ff_dim, kernel_size=7, dropout=dropout)
            for _ in range(layers)
        ])
        self.mask_embed = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def _embed_inputs(self, k_542: torch.Tensor) -> torch.Tensor:
        if k_542.size(-1) == 542 and self.in_dim == 542:
            x = enrich_stream_k_with_handshape(k_542)
        else:
            x = k_542
        return self.proj(self.input_norm(x))

    def forward(
        self,
        k_542: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        mask_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode (B, T, 542) -> (enc_out: (B, T', d_model), out_mask: (B, T'))."""
        x = self._embed_inputs(k_542)
        if mask_indices is not None:
            m_tok = mask_indices.unsqueeze(-1)
            x = torch.where(m_tok, self.mask_embed.expand_as(x), x)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(dtype=x.dtype)

        h = self.stem(x.transpose(1, 2)).transpose(1, 2)  # (B, ceil(T/2), d_model)
        t_out = h.size(1)

        if mask is not None:
            out_mask = F.adaptive_max_pool1d(mask.float().unsqueeze(1), t_out).squeeze(1) > 0.5
            empty = ~out_mask.any(dim=1)
            if empty.any():
                out_mask = out_mask.clone()
                out_mask[empty, 0] = True
            h = h * out_mask.unsqueeze(-1).to(dtype=h.dtype)
        else:
            out_mask = torch.ones((h.size(0), t_out), dtype=torch.bool, device=h.device)

        # BiGRU captures local frame-to-frame motion transitions before global Conformer self-attention
        lengths = out_mask.long().sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        gru_out, _ = self.gru(packed)
        gru_unpacked, _ = nn.utils.rnn.pad_packed_sequence(gru_out, batch_first=True, total_length=t_out)
        h = self.gru_norm(h + gru_unpacked)

        h = self.pos(h)
        for blk in self.blocks:
            h = blk(h, mask=out_mask)
        return h, out_mask

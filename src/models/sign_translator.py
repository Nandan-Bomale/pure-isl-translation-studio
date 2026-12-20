from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
from .encoder import (
    ConvStem,
    PositionalEncoding,
    TemporalTransformerEncoder,
    TemporalPerceiverResampler,
    align_streams_temporally,
)
from .fusion import build_fusion


class SignTranslator(nn.Module):
    """End-to-end multi-stream Continuous Sign Language Translation model with Perceiver Resampler."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        lm: nn.Module,
        stream_dims: Optional[Dict[str, int]] = None,
        stem_strides: Optional[Dict[str, int]] = None
    ):
        super().__init__()
        self.cfg = cfg
        d_model = cfg["model"]["d_model"]
        self.streams = cfg["model"]["streams"]
        fusion_type = cfg["model"].get("fusion", "concat")
        dropout = cfg["model"].get("dropout", 0.1)
        self.num_visual_tokens = int(cfg["model"].get("num_visual_tokens", 0))

        if stream_dims is None:
            stream_dims = {
                "V": 768,
                "H": 768,
                "K": 542,
            }
        self.stream_dims = {k: stream_dims[k] for k in self.streams}

        if stem_strides is None:
            stem_strides = {
                "V": 1,
                "H": 2,
                "K": 2,
            }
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

        self.resampler: Optional[TemporalPerceiverResampler] = None
        if self.num_visual_tokens > 0:
            self.resampler = TemporalPerceiverResampler(
                d_model=d_model,
                num_latents=self.num_visual_tokens,
                heads=cfg["model"].get("heads", 8),
                dropout=dropout,
            )

        lm_dim = lm.config.d_model
        self.to_lm = nn.Sequential(
            nn.Linear(d_model, lm_dim),
            nn.LayerNorm(lm_dim)
        )
        self.lm = lm

    def encode(
        self,
        feats: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode multi-stream features cleanly without min_t truncation."""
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

        if self.resampler is not None:
            x, aligned_mask = self.resampler(x, mask=aligned_mask)

        lm_embeds = self.to_lm(x)
        target_dtype = next(self.lm.parameters()).dtype
        lm_embeds = lm_embeds.to(dtype=target_dtype)
        return lm_embeds, aligned_mask

    def forward(
        self,
        feats: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Any:
        x, aligned_mask = self.encode(feats, mask)
        from transformers.modeling_outputs import BaseModelOutput
        encoder_outputs = BaseModelOutput(last_hidden_state=x)
        outputs = self.lm(
            encoder_outputs=encoder_outputs,
            attention_mask=aligned_mask.long(),
            labels=labels
        )
        return outputs

    @torch.no_grad()
    def translate(
        self,
        feats: Dict[str, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        **gen_kwargs
    ) -> torch.Tensor:
        x, aligned_mask = self.encode(feats, mask)
        from transformers.modeling_outputs import BaseModelOutput
        encoder_outputs = BaseModelOutput(last_hidden_state=x)
        generated_ids = self.lm.generate(
            encoder_outputs=encoder_outputs,
            attention_mask=aligned_mask.long(),
            **gen_kwargs
        )
        return generated_ids

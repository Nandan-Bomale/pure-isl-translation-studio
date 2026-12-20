import torch
import torch.nn as nn
from typing import Dict, List


class ConcatFusion(nn.Module):
    """Concatenate stream representations along feature dim and project to d_model."""
    def __init__(self, d_model: int, num_streams: int, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model * num_streams, d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, stream_tensors: List[torch.Tensor]) -> torch.Tensor:
        # Each tensor is (B, T, d_model)
        cat = torch.cat(stream_tensors, dim=-1)  # (B, T, d_model * num_streams)
        return self.proj(cat)


class GatedFusion(nn.Module):
    """Learn a per-stream sigmoid gating weight and combine representations."""
    def __init__(self, d_model: int, num_streams: int, dropout: float = 0.1):
        super().__init__()
        self.num_streams = num_streams
        self.gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Sigmoid()
            ) for _ in range(num_streams)
        ])
        self.combine = nn.Sequential(
            nn.Linear(d_model * num_streams, d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, stream_tensors: List[torch.Tensor]) -> torch.Tensor:
        # Apply learned gate to each stream
        gated = [gate(x) * x for gate, x in zip(self.gates, stream_tensors)]
        cat = torch.cat(gated, dim=-1)
        return self.combine(cat)


def build_fusion(fusion_type: str, d_model: int, num_streams: int, dropout: float = 0.1) -> nn.Module:
    """Factory function for stream fusion module."""
    if fusion_type == "gated":
        return GatedFusion(d_model, num_streams, dropout)
    elif fusion_type == "concat":
        return ConcatFusion(d_model, num_streams, dropout)
    else:
        raise ValueError(f"Unknown fusion type: {fusion_type}. Choose 'concat' or 'gated'.")

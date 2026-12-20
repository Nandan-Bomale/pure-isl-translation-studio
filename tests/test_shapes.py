import pytest
import torch
import torch.nn as nn
from src.models.encoder import ConvStem, PositionalEncoding, TemporalTransformerEncoder
from src.models.fusion import ConcatFusion, GatedFusion


def test_conv_stem_shapes():
    b, t, d = 2, 48, 512
    x = torch.randn(b, t, d)
    
    stem_4x = ConvStem(d_model=d, stride_total=4)
    out_4x = stem_4x(x)
    assert out_4x.shape == (b, 12, d)

    stem_1x = ConvStem(d_model=d, stride_total=1)
    out_1x = stem_1x(x)
    assert out_1x.shape == (b, t, d)


def test_positional_encoding():
    b, t, d = 2, 30, 512
    x = torch.randn(b, t, d)
    pos = PositionalEncoding(d_model=d)
    out = pos(x)
    assert out.shape == (b, t, d)


def test_fusion_modules():
    b, t, d = 2, 16, 512
    streams = [torch.randn(b, t, d), torch.randn(b, t, d), torch.randn(b, t, d)]
    
    concat = ConcatFusion(d_model=d, num_streams=3)
    out_concat = concat(streams)
    assert out_concat.shape == (b, t, d)

    gated = GatedFusion(d_model=d, num_streams=3)
    out_gated = gated(streams)
    assert out_gated.shape == (b, t, d)


def test_temporal_transformer():
    b, t, d = 2, 20, 512
    x = torch.randn(b, t, d)
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, 15:] = False  # sequence 0 has padding after 15

    transformer = TemporalTransformerEncoder(d_model=d, layers=2, heads=4, ff_dim=1024)
    out = transformer(x, mask=mask)
    assert out.shape == (b, t, d)

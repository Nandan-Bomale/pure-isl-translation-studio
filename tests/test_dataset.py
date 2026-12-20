import pytest
import torch
from unittest.mock import MagicMock
from src.data.collate import SignCollateFn


def test_sign_collate_fn():
    # Mock tokenizer
    mock_tokenizer = MagicMock()
    mock_tokenizer.pad_token_id = 0
    mock_tokenizer.return_value = {
        "input_ids": torch.tensor([[10, 20, 0, 0], [15, 25, 35, 45]])
    }

    collate = SignCollateFn(tokenizer=mock_tokenizer, max_text_tokens=10)

    # Batch with two samples of different temporal lengths
    batch = [
        {
            "clip_id": "clip_001",
            "text": "hello world",
            "feats": {
                "V": torch.randn(8, 768),
                "K": torch.randn(32, 286)
            }
        },
        {
            "clip_id": "clip_002",
            "text": "continuous sign language",
            "feats": {
                "V": torch.randn(12, 768),
                "K": torch.randn(48, 286)
            }
        }
    ]

    out = collate(batch)
    assert out["feats"]["V"].shape == (2, 12, 768)
    assert out["feats"]["K"].shape == (2, 48, 286)
    assert out["mask"].shape == (2, 12)
    assert out["mask"][0, 8:].all() == False
    assert out["mask"][0, :8].all() == True
    # Pad token replaced by -100
    assert (out["labels"][0, 2:] == -100).all()

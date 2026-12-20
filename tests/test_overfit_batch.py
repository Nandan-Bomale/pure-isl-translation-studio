import pytest
import torch
import torch.nn as nn
from src.models.sign_translator import SignTranslator


class DummyLMConfig:
    d_model = 128
    vocab_size = 100


class DummyLM(nn.Module):
    """Minimal mock language model for unit testing overfit capability."""
    def __init__(self):
        super().__init__()
        self.config = DummyLMConfig()
        self.head = nn.Linear(128, 100)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, inputs_embeds=None, encoder_outputs=None, attention_mask=None, labels=None):
        if encoder_outputs is not None:
            inputs_embeds = encoder_outputs.last_hidden_state
        logits = self.head(inputs_embeds)  # (B, T, 100)
        loss = None
        if labels is not None:
            # Simple alignment loss for testing
            min_len = min(logits.size(1), labels.size(1))
            loss = self.loss_fn(
                logits[:, :min_len, :].reshape(-1, 100),
                labels[:, :min_len].reshape(-1)
            )
        class Output:
            pass
        out = Output()
        out.loss = loss
        out.logits = logits
        return out


def test_overfit_single_batch():
    torch.manual_seed(42)
    cfg = {
        "model": {
            "d_model": 128,
            "layers": 2,
            "heads": 4,
            "ff": 256,
            "dropout": 0.0,
            "fusion": "concat",
            "streams": ["V", "K"]
        }
    }
    stream_dims = {"V": 64, "K": 32}
    stem_strides = {"V": 1, "K": 1}

    dummy_lm = DummyLM()
    model = SignTranslator(cfg, dummy_lm, stream_dims=stream_dims, stem_strides=stem_strides)
    
    # 2 synthetic clips
    b = 2
    feats = {
        "V": torch.randn(b, 8, 64),
        "K": torch.randn(b, 8, 32)
    }
    mask = torch.ones(b, 8, dtype=torch.bool)
    labels = torch.randint(1, 99, (b, 8))

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    initial_loss = model(feats, mask, labels).loss.item()
    for _ in range(40):
        optimizer.zero_grad()
        loss = model(feats, mask, labels).loss
        loss.backward()
        optimizer.step()

    final_loss = model(feats, mask, labels).loss.item()
    print(f"Overfit test: initial loss = {initial_loss:.4f}, final loss = {final_loss:.4f}")
    assert final_loss < 0.2
    assert final_loss < initial_loss * 0.1

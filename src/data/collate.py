from typing import Any, Dict, List, Optional
import torch


class SignCollateFn:
    """Collate function that dynamically pads multi-stream feature sequences, per-stream masks, and tokenizes text."""

    def __init__(self, tokenizer: Optional[Any] = None, max_text_tokens: int = 64):
        self.tokenizer = tokenizer
        self.max_text_tokens = max_text_tokens

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        clip_ids = [item["clip_id"] for item in batch]
        texts = [item["text"] for item in batch]
        streams = list(batch[0]["feats"].keys())

        padded_feats = {}
        stream_masks = {}
        for s in streams:
            lengths = [item["feats"][s].size(0) for item in batch]
            max_len = max(lengths)
            dim = batch[0]["feats"][s].size(1)
            padded = torch.zeros(len(batch), max_len, dim, dtype=torch.float32)
            m = torch.zeros(len(batch), max_len, dtype=torch.bool)
            for i, item in enumerate(batch):
                seq = item["feats"][s]
                padded[i, :seq.size(0), :] = seq
                m[i, :seq.size(0)] = True
            padded_feats[s] = padded
            stream_masks[s] = m

        # Keep legacy mask aligned to streams[0] while exposing full per-stream masks in stream_masks
        ref_stream = streams[0]
        mask = stream_masks[ref_stream]

        labels = None
        if self.tokenizer is not None:
            tokenized = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_text_tokens,
                return_tensors="pt"
            )
            labels = tokenized["input_ids"]
            labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "clip_ids": clip_ids,
            "texts": texts,
            "feats": padded_feats,
            "mask": mask,
            "stream_masks": stream_masks,
            "labels": labels,
        }

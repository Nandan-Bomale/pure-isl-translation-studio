import os
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SignDataset(Dataset):
    """Memory-mapped dataset loading cached multi-stream features per clip."""
    def __init__(
        self,
        manifest_path: str,
        split_path: Optional[str] = None,
        cache_dir: str = "cache",
        streams: Optional[List[str]] = None,
        max_frames: int = 300,
        tokenizer: Optional[Any] = None,
        max_text_tokens: int = 64
    ):
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.streams = streams if streams is not None else ["V", "H", "K"]
        self.max_frames = max_frames
        self.tokenizer = tokenizer
        self.max_text_tokens = max_text_tokens

        # Load manifest
        df = pd.read_csv(manifest_path)
        if split_path is not None and os.path.exists(split_path):
            with open(split_path, "r", encoding="utf-8") as f:
                allowed_ids = set(json.load(f))
            df = df[df["clip_id"].isin(allowed_ids)]

        self.df = df.reset_index(drop=True)
        self.clip_ids = self.df["clip_id"].tolist()
        self.texts = self.df["text"].fillna("").astype(str).tolist()

    def __len__(self) -> int:
        return len(self.clip_ids)

    def _load_stream_feat(self, stream: str, clip_id: str) -> np.ndarray:
        """Load single stream feature array lazily using memory-mapping."""
        feat_path = self.cache_dir / stream / f"{clip_id}.npy"
        if not feat_path.exists():
            raise FileNotFoundError(f"Missing cached feature for {stream}: {feat_path}")
        # Memory-mapped read for high throughput and low RAM footprint
        arr = np.load(feat_path, mmap_mode="r")
        # Ensure array is in fp32 for torch tensors
        return np.array(arr, dtype=np.float32)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        clip_id = self.clip_ids[idx]
        text = self.texts[idx]

        feats = {}
        for s in self.streams:
            f = self._load_stream_feat(s, clip_id)
            if len(f) > self.max_frames:
                f = f[:self.max_frames]
            feats[s] = torch.from_numpy(f)

        item = {
            "clip_id": clip_id,
            "text": text,
            "feats": feats
        }
        return item

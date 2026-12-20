from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np


class BaseFeatureExtractor(ABC):
    """Abstract base class for all feature extraction streams (V, H, K)."""
    
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    @abstractmethod
    def extract_from_video(self, video_path: str) -> np.ndarray:
        """Extract features from a single raw video path.
        
        Returns:
            np.ndarray of shape (T, feature_dim), dtype=float16 or float32.
        """
        pass

    @abstractmethod
    def output_dim(self) -> int:
        """Return the feature dimension per time step."""
        pass

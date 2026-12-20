import os
import random
import yaml
from pathlib import Path
from typing import Any, Dict
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from a YAML file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Detect and return the appropriate PyTorch device."""
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        bf16_ok = torch.cuda.is_bf16_supported()
        print(f"[Device] Using GPU: {props.name} ({vram_gb:.2f} GB VRAM, bf16 supported: {bf16_ok})")
        return device
    print("[Device] Using CPU")
    return torch.device("cpu")

"""Seeds, device and project-relative paths."""

import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_device(preference: str = "auto") -> torch.device:
    """'auto' picks the GPU when one is available, otherwise the CPU."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def project_path(relative: str | Path) -> Path:
    """Paths are relative to the project root, wherever the script is run from."""
    return PROJECT_ROOT / relative

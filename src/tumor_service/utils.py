from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch


def set_deterministic(seed: int = 0) -> None:
    """Set seeds and backend flags for deterministic inference where possible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # CuDNN flags (ignored on non-CUDA backends)
    try:
        torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
        torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]
    except Exception:
        pass


def sha256sum(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def model_info_payload(model_name: str, weights_path: Path, class_names: Dict[int, str]) -> Dict[str, Any]:
    return {
        "model_name": model_name,
        "weights_path": str(weights_path),
        "weights_sha256": sha256sum(weights_path),
        "num_classes": len(class_names or {}),
        "class_names": class_names,
    }


"""Application configuration for ensemble YOLO inference."""
from __future__ import annotations

import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

MODELS_DIR = BASE_DIR / "models"
STORAGE_DIR = BASE_DIR / "storage"
HISTORY_DIR = Path(os.getenv("YOLO_HISTORY_DIR", str(STORAGE_DIR / "images")))
CORS_ORIGINS = [origin.strip() for origin in os.getenv("YOLO_CORS_ORIGINS", "http://localhost:3002").split(",") if origin.strip()]

MODEL_PATHS: List[Path] = [
    MODELS_DIR / "yolo_v8.pt",
    MODELS_DIR / "yolo_v9.pt",
    MODELS_DIR / "yolo_v11.pt",
]

CONFIDENCE_THRESHOLD = float(os.getenv("YOLO_CONFIDENCE", "0.25"))
IOU_THRESHOLD = float(os.getenv("YOLO_IOU", "0.45"))
IMG_SIZE = int(os.getenv("YOLO_IMAGE_SIZE", "640"))
USE_TTA = os.getenv("YOLO_TTA", "false").lower() in {"1", "true", "yes"}

_env_device = os.getenv("YOLO_DEVICE")
if _env_device:
    DEVICE = _env_device
else:
    try:
        import torch  # type: ignore

        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        DEVICE = "cpu"

VOTE_REQUIRED_MATCHES = int(os.getenv("YOLO_VOTE_REQUIRED", "2"))
VOTE_TIEBREAK_PRIORITY = os.getenv("YOLO_TIEBREAK_PRIORITY", "confidence")

# Reproducibility controls
DETERMINISTIC = os.getenv("YOLO_DETERMINISTIC", "true").lower() in {"1", "true", "yes"}
RANDOM_SEED = int(os.getenv("YOLO_SEED", "0"))

__all__ = [
    "MODEL_PATHS",
    "CONFIDENCE_THRESHOLD",
    "IOU_THRESHOLD",
    "IMG_SIZE",
    "USE_TTA",
    "DEVICE",
    "VOTE_REQUIRED_MATCHES",
    "VOTE_TIEBREAK_PRIORITY",
    "DETERMINISTIC",
    "RANDOM_SEED",
    "HISTORY_DIR",
    "CORS_ORIGINS",
]

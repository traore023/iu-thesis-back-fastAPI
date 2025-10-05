"""Convenience exports so Vertex AI-style imports resolve cleanly."""

from tumor_service.main import app
from tumor_service.inference import (
    ensure_models_loaded,
    merge_parameters,
    run_ensemble,
    load_image_from_bytes,
)

__all__ = [
    "app",
    "ensure_models_loaded",
    "merge_parameters",
    "run_ensemble",
    "load_image_from_bytes",
]

"""YOLO ensemble helpers aligned with the Vertex AI reference layout."""
from __future__ import annotations

from typing import Optional, Tuple

from tumor_service.inference import (
    ensure_models_loaded,
    merge_parameters,
    run_ensemble,
    load_image_from_bytes,
)
from tumor_service.schemas import InferenceParameters, ModelPrediction, VotingDecision


def predict_from_bytes(
    payload: bytes,
    overrides: Optional[InferenceParameters] = None,
) -> Tuple[VotingDecision, list[ModelPrediction], bytes, str, bool]:
    """Decode raw image bytes and run the YOLO ensemble."""
    image = load_image_from_bytes(payload)
    ensure_models_loaded()
    return run_ensemble(image=image, raw_bytes=payload, overrides=overrides)


__all__ = [
    "predict_from_bytes",
    "ensure_models_loaded",
    "merge_parameters",
    "run_ensemble",
    "load_image_from_bytes",
]

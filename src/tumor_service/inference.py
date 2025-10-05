"""Shared inference helpers for ensemble YOLO predictions."""
from __future__ import annotations

import io
from typing import List, Optional, Tuple

from PIL import Image, UnidentifiedImageError

from . import config
from .annotate import draw_fused_box
from .boxes import fuse_consensus_box
from .model_runner import YOLOModelRunner, load_models
from .schemas import InferenceParameters, ModelPrediction, VotingDecision
from .utils import model_info_payload, set_deterministic
from .voting import voting_result

_MODEL_RUNNERS: List[YOLOModelRunner] = []


def ensure_models_loaded() -> List[YOLOModelRunner]:
    """Load YOLO checkpoints if they have not been initialised yet."""
    global _MODEL_RUNNERS
    if not _MODEL_RUNNERS:
        if config.DETERMINISTIC:
            set_deterministic(config.RANDOM_SEED)
        _MODEL_RUNNERS = load_models(config.MODEL_PATHS)
    return _MODEL_RUNNERS


def clear_loaded_models() -> None:
    """Reset the in-memory model cache (mainly for tests)."""
    global _MODEL_RUNNERS
    _MODEL_RUNNERS = []


def merge_parameters(
    global_params: Optional[InferenceParameters],
    instance_params: Optional[InferenceParameters],
) -> Optional[InferenceParameters]:
    """Overlay per-instance inference parameters on top of global defaults."""
    merged: dict = {}
    if global_params is not None:
        merged.update(global_params.model_dump(exclude_none=True, by_alias=False))
    if instance_params is not None:
        merged.update(instance_params.model_dump(exclude_none=True, by_alias=False))
    return InferenceParameters(**merged) if merged else None


def resolve_mime_type(image: Image.Image, annotated: bool) -> str:
    if annotated:
        return "image/png"
    fmt = (image.format or "").upper()
    return Image.MIME.get(fmt, "image/png")


def run_ensemble(
    image: Image.Image,
    raw_bytes: bytes,
    overrides: Optional[InferenceParameters] = None,
) -> Tuple[VotingDecision, List[ModelPrediction], bytes, str, bool]:
    """Execute ensemble inference and optionally annotate the consensus box."""

    runners = ensure_models_loaded()

    confidence = overrides.confidence if overrides else None
    iou = overrides.iou if overrides else None
    image_size = overrides.image_size if overrides else None

    predictions = [
        runner.predict(
            image.copy(),
            confidence=confidence,
            iou=iou,
            img_size=image_size,
        )
        for runner in runners
    ]

    decision = voting_result(predictions)
    fused_box_bytes: Optional[bytes] = None
    annotated = False

    if decision.final_class_id is not None:
        fused = fuse_consensus_box(predictions, decision.final_class_id)
        if fused is not None:
            fused_box, total_conf = fused
            decision.fused_bbox = fused_box
            decision.confidence = round(total_conf, 3)
            fused_box_bytes = draw_fused_box(
                image=image.copy(),
                bbox=fused_box,
                label=decision.final_class_name,
                confidence=decision.confidence,
                agreement=decision.agreement,
            )
            annotated = True

    output_bytes = fused_box_bytes if fused_box_bytes is not None else raw_bytes
    mime_type = resolve_mime_type(image, annotated)

    return decision, predictions, output_bytes, mime_type, annotated


def load_image_from_bytes(payload: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(payload)) as pil_image:
            pil_image.load()
            return pil_image.copy()
    except UnidentifiedImageError as exc:
        raise ValueError("Unable to decode image bytes") from exc


__all__ = [
    "ensure_models_loaded",
    "clear_loaded_models",
    "merge_parameters",
    "resolve_mime_type",
    "run_ensemble",
    "load_image_from_bytes",
    "model_info_payload",
]

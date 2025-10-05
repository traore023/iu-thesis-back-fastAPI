"""Model loading and prediction helpers for YOLO ensemble."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

from PIL import Image
import torch
from ultralytics import YOLO

from . import config
from .schemas import BoundingBox, Detection, ModelPrediction


def _ensure_rgb(image: Image.Image) -> Image.Image:
    """Normalize input images to RGB for YOLO."""
    if image.mode == "RGB":
        return image
    if image.mode in {"L", "I", "F"}:
        return image.convert("RGB")
    return image.convert("RGB")


class YOLOModelRunner:
    """Wraps a single YOLO model checkpoint for inference."""

    def __init__(self, weights_path: Path):
        self.weights_path = Path(weights_path)
        self.model = YOLO(str(self.weights_path))
        self.model_name = self.weights_path.stem
        self.class_names = self.model.names
        # Ensure model is on the intended device and in eval/float32 mode for consistency
        try:
            # Underlying torch model
            torch_model = getattr(self.model, "model", None)
            if torch_model is not None:
                torch_model.to(config.DEVICE)
                torch_model.eval()
                torch_model.float()
        except Exception:
            # Fall back silently; predict() still passes device
            pass

    def predict(
        self,
        image: Image.Image,
        confidence: Optional[float] = None,
        iou: Optional[float] = None,
        img_size: Optional[int] = None,
    ) -> ModelPrediction:
        normalized = _ensure_rgb(image)
        results = self.model.predict(
            normalized,
            imgsz=img_size or config.IMG_SIZE,
            conf=confidence if confidence is not None else config.CONFIDENCE_THRESHOLD,
            iou=iou if iou is not None else config.IOU_THRESHOLD,
            device=config.DEVICE,
            augment=config.USE_TTA,
            verbose=False,
        )

        detections: List[Detection] = []
        if not results:
            return ModelPrediction(model_name=self.model_name, detections=detections)

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return ModelPrediction(model_name=self.model_name, detections=detections)

        xyxy = boxes.xyxy.cpu().tolist() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy
        confidences = boxes.conf.cpu().tolist() if hasattr(boxes.conf, "cpu") else boxes.conf
        class_ids = boxes.cls.cpu().tolist() if hasattr(boxes.cls, "cpu") else boxes.cls

        for coords, conf, cls_id in zip(xyxy, confidences, class_ids):
            if coords is None or conf is None or cls_id is None:
                continue
            class_int = int(cls_id)
            detection = Detection(
                class_id=class_int,
                class_name=self.class_names.get(class_int, str(class_int)),
                confidence=float(conf),
                bbox=BoundingBox(
                    xmin=float(coords[0]),
                    ymin=float(coords[1]),
                    xmax=float(coords[2]),
                    ymax=float(coords[3]),
                ),
            )
            detections.append(detection)

        detections.sort(key=lambda d: d.confidence, reverse=True)
        top_detection = detections[0] if detections else None
        return ModelPrediction(model_name=self.model_name, top_detection=top_detection, detections=detections)


def load_models(model_paths: Iterable[Path]) -> List[YOLOModelRunner]:
    """Load all configured YOLO models."""
    runners: List[YOLOModelRunner] = []
    for path in model_paths:
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {resolved}")
        runners.append(YOLOModelRunner(resolved))
    return runners

"""Pydantic schemas for the FastAPI ensemble service."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, ConfigDict


class BoundingBox(BaseModel):
    xmin: float = Field(..., description="Left coordinate in pixels")
    ymin: float = Field(..., description="Top coordinate in pixels")
    xmax: float = Field(..., description="Right coordinate in pixels")
    ymax: float = Field(..., description="Bottom coordinate in pixels")


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox


class ModelPrediction(BaseModel):
    model_name: str
    top_detection: Optional[Detection] = None
    detections: List[Detection] = Field(default_factory=list)


class VotingDecision(BaseModel):
    final_class_id: Optional[int] = None
    final_class_name: Optional[str] = None
    confidence: Optional[float] = None
    max_confidence: Optional[int] = None
    agreement: int = 0
    votes: Dict[str, int] = Field(default_factory=dict)
    reason: Optional[str] = None
    fused_bbox: Optional[BoundingBox] = None


class PredictionResponse(BaseModel):
    decision: VotingDecision
    per_model: List[ModelPrediction]
    image: Optional["ImageEntry"] = None


class HealthResponse(BaseModel):
    status: str


class ModelInfo(BaseModel):
    model_name: str
    weights_path: str
    weights_sha256: str
    num_classes: int
    class_names: Dict[int, str]


class ImageEntry(BaseModel):
    filename: str
    url: str
    created_at: datetime
    size_bytes: int
    original_name: Optional[str] = None


class InferenceParameters(BaseModel):
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    iou: Optional[float] = Field(None, ge=0.0, le=1.0)
    image_size: Optional[int] = Field(None, alias="imgsz", gt=0)

    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class VertexInstance(BaseModel):
    image: str = Field(..., description="Base64-encoded image data")
    parameters: Optional[InferenceParameters] = None


class VertexPredictionRequest(BaseModel):
    instances: List[VertexInstance]
    parameters: Optional[InferenceParameters] = None


class VertexPredictionPayload(BaseModel):
    decision: VotingDecision
    per_model: List[ModelPrediction]
    annotated_image: Optional[str] = Field(
        None, description="Base64-encoded annotated image when voting reaches consensus"
    )
    image_mime_type: Optional[str] = Field(
        None, description="MIME type corresponding to annotated_image"
    )


class VertexPredictionResponse(BaseModel):
    predictions: List[VertexPredictionPayload]

"""FastAPI application exposing ensemble YOLO inference with voting."""
from __future__ import annotations

import base64
import binascii
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile, Request, status
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .schemas import (
    HealthResponse,
    PredictionResponse,
    ImageEntry,
    VertexPredictionRequest,
    VertexPredictionResponse,
    VertexPredictionPayload,
)
from .inference import (
    merge_parameters,
    run_ensemble,
    load_image_from_bytes,
    ensure_models_loaded,
    model_info_payload,
)
from . import storage

app = FastAPI(title="Tumor Detection Voting Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/jpg",
    "image/bmp",
    "image/tiff",
}


@app.on_event("startup")
async def _startup() -> None:
    ensure_models_loaded()


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/models")
async def models_info():
    """Expose basic info to verify weights equality and labels."""
    runners = ensure_models_loaded()
    return [
        model_info_payload(r.model_name, r.weights_path, r.class_names)
        for r in runners
    ]


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile = File(...)) -> PredictionResponse:
    if file.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported media type. Upload a valid image file.")

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = load_image_from_bytes(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Unable to decode image. Ensure the file is a valid image.") from exc

    try:
        ensure_models_loaded()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    decision, predictions, image_bytes, _, annotated = run_ensemble(
        image=image,
        raw_bytes=payload,
    )

    suffix = ".png" if annotated else None
    stored = storage.save_image(image_bytes, file.filename, suffix=suffix)
    image_url = request.url_for("download_image", filename=stored.filename)
    image_entry = ImageEntry(
        filename=stored.filename,
        url=str(image_url),
        created_at=stored.created_at,
        size_bytes=stored.size_bytes,
        original_name=stored.original_name,
    )

    return PredictionResponse(decision=decision, per_model=predictions, image=image_entry)


@app.post("/predict-vertex", response_model=VertexPredictionResponse)
async def predict_vertex(payload: VertexPredictionRequest) -> VertexPredictionResponse:
    if not payload.instances:
        raise HTTPException(status_code=400, detail="No instances provided.")

    try:
        ensure_models_loaded()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    responses: List[VertexPredictionPayload] = []

    for idx, instance in enumerate(payload.instances):
        try:
            decoded = base64.b64decode(instance.image, validate=True)
        except binascii.Error as exc:
            raise HTTPException(status_code=400, detail=f"Instance {idx}: invalid base64 image data.") from exc

        if not decoded:
            raise HTTPException(status_code=400, detail=f"Instance {idx}: image payload is empty.")

        try:
            image = load_image_from_bytes(decoded)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Instance {idx}: unable to decode image bytes.") from exc

        overrides = merge_parameters(payload.parameters, instance.parameters)
        decision, per_model, output_bytes, mime_type, annotated = run_ensemble(
            image=image,
            raw_bytes=decoded,
            overrides=overrides,
        )

        encoded_annotation = None
        if annotated:
            encoded_annotation = base64.b64encode(output_bytes).decode("ascii")

        responses.append(
            VertexPredictionPayload(
                decision=decision,
                per_model=per_model,
                annotated_image=encoded_annotation,
                image_mime_type=mime_type if encoded_annotation else None,
            )
        )

    return VertexPredictionResponse(predictions=responses)


@app.get("/images", response_model=List[ImageEntry])
async def list_images(request: Request) -> List[ImageEntry]:
    entries = []
    for stored_image in storage.list_images():
        url = request.url_for("download_image", filename=stored_image.filename)
        entries.append(
            ImageEntry(
                filename=stored_image.filename,
                url=str(url),
                created_at=stored_image.created_at,
                size_bytes=stored_image.size_bytes,
                original_name=stored_image.original_name,
            )
        )
    return entries


@app.get("/images/{filename}")
async def download_image(filename: str) -> FileResponse:
    try:
        path = storage.get_image_path(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Image not found") from exc
    return FileResponse(path)


@app.delete("/images/{filename}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_image(filename: str) -> None:
    try:
        storage.delete_image(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Image not found") from exc


@app.delete("/images", status_code=status.HTTP_204_NO_CONTENT)
async def delete_all_images() -> None:
    storage.delete_all_images()

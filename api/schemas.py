"""Pydantic schemas of the EmotionVision API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x: int = Field(..., ge=0, description="left (pixels)")
    y: int = Field(..., ge=0, description="top (pixels)")
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)


class FacePrediction(BaseModel):
    box: BoundingBox
    detection_score: float = Field(..., ge=0, le=1, description="face detector confidence")
    label: str = Field(..., examples=["happiness"])
    confidence: float = Field(..., ge=0, le=1)
    uncertain: bool = Field(..., description="True if confidence < uncertainty threshold")
    probabilities: dict[str, float]
    heatmap_png_base64: str | None = Field(
        None, description="Grad-CAM overlay on the face crop (only for /explain)")


class PredictionResponse(BaseModel):
    faces: list[FacePrediction]
    n_faces: int
    face_detected: bool = Field(..., description="False -> no face found, whole image was classified")
    image_width: int
    image_height: int
    inference_ms: float


class ModelInfo(BaseModel):
    model: str
    classes: list[str]
    input_size: int
    onnx_path: str
    uncertainty_threshold: float
    providers: list[str]
    # Traceability (additive fields: existing clients are unaffected)
    model_version: str = Field("unknown", description="MODEL_VERSION env, e.g. the MLflow registry version")
    model_md5: str = Field("", description="md5 of the ONNX file (same hash as dvc.lock, stage `export`)")
    git_sha: str = Field("unknown", description="Git commit the image was built from (GIT_SHA)")


class Health(BaseModel):
    status: str
    model_loaded: bool


class Liveness(BaseModel):
    status: str = Field(..., examples=["alive"])


class Readiness(BaseModel):
    status: str = Field(..., examples=["ready"], description="ready | not_ready")
    model_loaded: bool
    warmup_ok: bool

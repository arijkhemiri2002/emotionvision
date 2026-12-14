"""EmotionVision API (FastAPI, async).

Run locally:
    uvicorn api.main:app --reload --port 8000
Docs:
    http://localhost:8000/docs
Observability:
    GET /metrics        Prometheus metrics (HTTP, inference stages, prediction distribution)
    GET /health/live    liveness  (process up)
    GET /health/ready   readiness (model loaded + warm-up inference OK), 503 otherwise
    GET /health         unchanged, kept for the Docker healthcheck and the frontend
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from api import metrics
from api.inference import EmotionEngine
from api.observability import ObservabilityMiddleware, log, setup_logging
from api.schemas import Health, Liveness, ModelInfo, PredictionResponse, Readiness

MODEL_PATH = os.getenv("MODEL_PATH", "models/emotionvision.onnx")
CONFIG_PATH = os.getenv("CONFIG_PATH", "models/model_config.json")
DETECTOR_PATH = os.getenv("DETECTOR_PATH", "models/face_detector/yunet.onnx")
UNCERTAINTY_THRESHOLD = float(os.getenv("UNCERTAINTY_THRESHOLD", "0.40"))
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "8"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "unknown")
GIT_SHA = os.getenv("GIT_SHA", "unknown")
REFERENCE_STATS_PATH = os.getenv("REFERENCE_STATS_PATH", "reports/data_stats.json")
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

state: dict = {}
setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ONNX model and face detector once at startup (fails fast if they are missing)
    engine = EmotionEngine(MODEL_PATH, CONFIG_PATH, DETECTOR_PATH, UNCERTAINTY_THRESHOLD)
    state["engine"] = engine
    try:
        engine.warmup()
        state["ready"] = True
    except Exception:
        state["ready"] = False
        log.exception("model warm-up failed")
    metrics.MODEL_READY.set(1 if state["ready"] else 0)
    metrics.init_label_series(engine.classes)
    try:
        metrics.load_reference_distribution(REFERENCE_STATS_PATH, engine.classes)
    except (OSError, KeyError, ValueError) as e:  # monitoring baseline only: never blocks serving
        log.warning("no prediction-distribution baseline", extra={"path": REFERENCE_STATS_PATH, "error": str(e)})
    metrics.MODEL_INFO.info({
        "model": engine.model_name, "version": MODEL_VERSION, "md5": engine.model_md5,
        "input_size": str(engine.input_size), "git_sha": GIT_SHA,
        "uncertainty_threshold": str(engine.uncertainty_threshold),
    })
    log.info("model loaded", extra={"model": engine.model_name, "model_version": MODEL_VERSION,
                                    "model_md5": engine.model_md5, "git_sha": GIT_SHA,
                                    "ready": state["ready"]})
    yield
    state.clear()
    metrics.MODEL_READY.set(0)


app = FastAPI(
    title="EmotionVision API",
    description="Facial expression recognition (7 classes) with Grad-CAM explanations - ONNX Runtime.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(ObservabilityMiddleware)


def _engine() -> EmotionEngine:
    engine = state.get("engine")
    if engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return engine


def _reject(endpoint: str, reason: str, status: int, detail: str) -> HTTPException:
    metrics.INFERENCE_ERRORS.labels(endpoint, reason).inc()
    log.info("request rejected", extra={"endpoint": endpoint, "reason": reason})
    return HTTPException(status_code=status, detail=detail)


async def _read_image(file: UploadFile, endpoint: str) -> bytes:
    if file.content_type not in ALLOWED_TYPES:
        raise _reject(endpoint, "unsupported_type", 415,
                      f"Unsupported type {file.content_type}. Allowed: {sorted(ALLOWED_TYPES)}")
    data = await file.read()
    if not data:
        raise _reject(endpoint, "empty_file", 400, "Empty file")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise _reject(endpoint, "too_large", 413, f"File larger than {MAX_UPLOAD_MB} MB")
    metrics.UPLOAD_BYTES.labels(endpoint).observe(len(data))
    return data


async def _run(file: UploadFile, explain: bool, max_faces: int) -> dict:
    endpoint = "explain" if explain else "predict"
    data = await _read_image(file, endpoint)
    try:
        # CPU-bound ONNX inference runs in a worker thread so the event loop stays free
        result = await run_in_threadpool(_engine().predict, data, explain, max_faces)
    except ValueError as e:
        raise _reject(endpoint, "decode_error", 400, str(e)) from e
    metrics.observe_prediction(endpoint, result)
    log.info("prediction", extra={
        "endpoint": endpoint, "n_faces": result["n_faces"], "face_detected": result["face_detected"],
        "labels": [f["label"] for f in result["faces"]], "inference_ms": result["inference_ms"],
    })
    return result


@app.get("/health", response_model=Health, tags=["system"])
async def health() -> Health:
    return Health(status="ok", model_loaded="engine" in state)


@app.get("/health/live", response_model=Liveness, tags=["system"])
async def liveness() -> Liveness:
    """The process is up and serving HTTP (does not check the model)."""
    return Liveness(status="alive")


@app.get("/health/ready", response_model=Readiness, tags=["system"],
         responses={503: {"model": Readiness, "description": "Model not loaded or warm-up failed"}})
async def readiness(response: Response) -> Readiness:
    """Ready to serve predictions: model loaded and the warm-up inference succeeded."""
    loaded, warm = "engine" in state, bool(state.get("ready"))
    if not (loaded and warm):
        response.status_code = 503
    return Readiness(status="ready" if loaded and warm else "not_ready", model_loaded=loaded, warmup_ok=warm)


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model/info", response_model=ModelInfo, tags=["system"])
async def model_info() -> ModelInfo:
    e = _engine()
    return ModelInfo(model=e.model_name, classes=e.classes, input_size=e.input_size,
                     onnx_path=e.onnx_path, uncertainty_threshold=e.uncertainty_threshold,
                     providers=e.session.get_providers(),
                     model_version=MODEL_VERSION, model_md5=e.model_md5, git_sha=GIT_SHA)


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(file: UploadFile = File(..., description="Image (jpg, png, webp, bmp)"),
                  max_faces: int = Query(5, ge=1, le=20)) -> dict:
    """Detect faces and return the expression + class probabilities for each face."""
    return await _run(file, explain=False, max_faces=max_faces)


@app.post("/explain", response_model=PredictionResponse, tags=["inference"])
async def explain(file: UploadFile = File(...),
                  max_faces: int = Query(5, ge=1, le=20)) -> dict:
    """Same as /predict + a Grad-CAM heatmap (base64 PNG) for each face."""
    return await _run(file, explain=True, max_faces=max_faces)

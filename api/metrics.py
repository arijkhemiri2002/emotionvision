"""Prometheus metrics of the EmotionVision API.

Defined once in this module (not in api/main.py, which tests reload) on the default
registry, so `/metrics` also exposes the process_* / python_* collectors.

Label rules (keep cardinality bounded):
    route    -> route template (e.g. /predict), "unmatched" for unknown paths, never the raw URL
    endpoint -> predict | explain
    label    -> one of the 7 model classes
    stage    -> decode | detect | preprocess | model | explain
    reason   -> fixed set of client-error reasons (see ERROR_REASONS)

The API runs a single uvicorn worker. With several workers, prometheus_client needs
multiprocess mode (PROMETHEUS_MULTIPROC_DIR) to aggregate the per-process values.
"""

from __future__ import annotations

import json
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram, Info

NS = "emotionvision"

# ------------------------------------------------------------------ HTTP (RED)
HTTP_REQUESTS = Counter(
    "http_requests", "HTTP requests by route template and status code.",
    ["method", "route", "status"], namespace=NS,
)
HTTP_LATENCY = Histogram(
    "http_request_duration_seconds", "End-to-end HTTP request latency (upload read included).",
    ["method", "route"], namespace=NS,
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0),
)
HTTP_IN_PROGRESS = Gauge(
    "http_requests_in_progress", "HTTP requests currently being processed.", ["method"], namespace=NS,
)

# ------------------------------------------------------------------ inference
INFERENCE_STAGE_LATENCY = Histogram(
    "inference_stage_duration_seconds", "Latency of each inference stage.",
    ["stage"], namespace=NS,
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
INFERENCE_REQUESTS = Counter(
    "inference_requests", "Successful inference requests, split by whether a face was detected.",
    ["endpoint", "face_detected"], namespace=NS,
)
FACES_PER_REQUEST = Histogram(
    "faces_per_request", "Faces detected per request (0 = no face, whole image classified).",
    ["endpoint"], namespace=NS, buckets=(0, 1, 2, 3, 5, 10, 20),
)
INFERENCE_ERRORS = Counter(
    "inference_errors", "Rejected inference requests by reason.", ["endpoint", "reason"], namespace=NS,
)
ERROR_REASONS = ("unsupported_type", "empty_file", "too_large", "decode_error")
UPLOAD_BYTES = Histogram(
    "upload_size_bytes", "Size of accepted uploads.", ["endpoint"], namespace=NS,
    buckets=(10e3, 50e3, 100e3, 250e3, 500e3, 1e6, 2e6, 4e6, 8e6),
)

# ------------------------------------------------------- model outputs (drift)
PREDICTIONS = Counter(
    "predictions", "Predicted class per face: basis of the prediction-distribution drift monitoring.",
    ["endpoint", "label"], namespace=NS,
)
UNCERTAIN_PREDICTIONS = Counter(
    "uncertain_predictions", "Faces whose top-class confidence is below the uncertainty threshold.",
    ["endpoint", "label"], namespace=NS,
)
PREDICTION_CONFIDENCE = Histogram(
    "prediction_confidence", "Top-class probability per face.", ["label"], namespace=NS,
    buckets=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)
FACE_DETECTION_SCORE = Histogram(
    "face_detection_score", "YuNet confidence of the detected faces.", namespace=NS,
    buckets=(0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0),
)

# Baseline of the prediction-distribution monitoring: class shares of the LABELLED dataset
# (reports/data_stats.json, DVC `prepare` output). Comparing live predictions with it detects a
# change in the model OUTPUTS; it does not by itself prove input data drift (see monitoring/README.md).
REFERENCE_CLASS_RATIO = Gauge(
    "reference_class_ratio", "Class share of the labelled dataset per split (reports/data_stats.json).",
    ["split", "label"], namespace=NS,
)

# ------------------------------------------------------------------ model state
MODEL_INFO = Info("model", "Served model (constant 1, details in the labels).", namespace=NS)
MODEL_READY = Gauge("model_ready", "1 when the model is loaded and the warm-up inference succeeded.", namespace=NS)


def init_label_series(classes: list[str]) -> None:
    """Create every (endpoint, label) series at 0, so a class that is never predicted still
    appears in the distribution (otherwise PromQL would silently drop it from the drift score)."""
    for endpoint in ("predict", "explain"):
        for label in classes:
            PREDICTIONS.labels(endpoint, label)
            UNCERTAIN_PREDICTIONS.labels(endpoint, label)
        for detected in ("true", "false"):
            INFERENCE_REQUESTS.labels(endpoint, detected)
        for reason in ERROR_REASONS:
            INFERENCE_ERRORS.labels(endpoint, reason)
    for label in classes:
        PREDICTION_CONFIDENCE.labels(label)


def load_reference_distribution(path: str | Path, classes: list[str]) -> dict[str, dict[str, float]]:
    """Expose the per-split class shares of data_stats.json; returns them (split -> label -> share)."""
    per_class = json.loads(Path(path).read_text())["per_class"]
    shares: dict[str, dict[str, float]] = {}
    for split, counts in per_class.items():
        total = sum(counts.get(c, 0) for c in classes)
        if total <= 0:
            continue
        shares[split] = {c: counts.get(c, 0) / total for c in classes}
        for c, share in shares[split].items():
            REFERENCE_CLASS_RATIO.labels(split, c).set(share)
    return shares


def observe_prediction(endpoint: str, result: dict) -> None:
    """Record the model-output metrics of one successful /predict or /explain response."""
    detected = result["face_detected"]
    INFERENCE_REQUESTS.labels(endpoint, str(detected).lower()).inc()
    FACES_PER_REQUEST.labels(endpoint).observe(result["n_faces"])
    for face in result["faces"]:
        label = face["label"]
        PREDICTIONS.labels(endpoint, label).inc()
        PREDICTION_CONFIDENCE.labels(label).observe(face["confidence"])
        if face["uncertain"]:
            UNCERTAIN_PREDICTIONS.labels(endpoint, label).inc()
        if detected:
            FACE_DETECTION_SCORE.observe(face["detection_score"])

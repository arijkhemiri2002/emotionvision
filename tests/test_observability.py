"""Structured logging, request IDs, health probes and model traceability."""

from __future__ import annotations

import json
import logging

import pytest

from api import observability


class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture()
def records():
    """Capture the `emotionvision` logger (it does not propagate, so caplog cannot see it)."""
    h = ListHandler()
    h.addFilter(observability.RequestIdFilter())
    logger = logging.getLogger(observability.LOGGER_NAME)
    old_level = logger.level
    logger.addHandler(h)
    logger.setLevel(logging.DEBUG)
    yield h.records
    logger.removeHandler(h)
    logger.setLevel(old_level)


# ------------------------------------------------------------------ request ID
def test_request_id_generated(client):
    rid = client.get("/health").headers["x-request-id"]
    assert len(rid) == 32 and int(rid, 16) >= 0


def test_request_id_propagated(client):
    assert client.get("/health", headers={"X-Request-ID": "abc-123.x_y"}).headers["x-request-id"] == "abc-123.x_y"


@pytest.mark.parametrize("bad", ["a b", "x" * 65, "line\nbreak", '{"json":1}'])
def test_unsafe_request_id_replaced(bad):
    rid = observability.resolve_request_id(bad)
    assert rid != bad and len(rid) == 32


def test_request_id_on_error_responses(client):
    r = client.post("/predict", files={"file": ("x.txt", b"hi", "text/plain")})
    assert r.status_code == 415 and "x-request-id" in r.headers


# ---------------------------------------------------------------------- logs
def test_access_log_has_request_fields(client, records):
    client.get("/model/info", headers={"X-Request-ID": "req-42"})
    access = [r for r in records if r.getMessage() == "request" and r.route == "/model/info"]
    assert access, "no access log record"
    rec = access[-1]
    assert rec.request_id == "req-42"
    assert rec.method == "GET" and rec.status == 200 and rec.duration_ms >= 0
    assert rec.levelno == logging.INFO


def test_prediction_log_shares_request_id(client, records, png_bytes):
    client.post("/predict", files={"file": ("x.png", png_bytes, "image/png")}, headers={"X-Request-ID": "pred-1"})
    pred = [r for r in records if r.getMessage() == "prediction"]
    assert pred and pred[-1].request_id == "pred-1"
    assert pred[-1].endpoint == "predict" and pred[-1].n_faces == 0 and len(pred[-1].labels) == 1


def test_probe_and_scrape_logs_are_debug(client, records):
    client.get("/metrics")
    client.get("/health/live")
    quiet = [r for r in records if r.getMessage() == "request" and r.route in ("/metrics", "/health/live")]
    assert quiet and all(r.levelno == logging.DEBUG for r in quiet)


def test_json_formatter_outputs_one_json_object():
    rec = logging.LogRecord("emotionvision", logging.INFO, __file__, 1, "request", None, None)
    rec.route, rec.status, rec.request_id = "/predict", 200, "rid-1"
    out = json.loads(observability.JsonFormatter().format(rec))
    assert out["msg"] == "request" and out["level"] == "INFO" and out["request_id"] == "rid-1"
    assert out["route"] == "/predict" and out["status"] == 200 and "ts" in out


def test_setup_logging_is_idempotent():
    logger = observability.setup_logging("INFO", "json")
    observability.setup_logging("INFO", "json")
    ours = [h for h in logger.handlers if getattr(h, "_emotionvision", False)]
    assert len(ours) == 1 and logger.propagate is False


def test_text_log_format(capsys):
    logger = observability.setup_logging("INFO", "text")
    try:
        logger.info("hello")
        assert "INFO emotionvision [-] hello" in capsys.readouterr().out
    finally:
        observability.setup_logging("INFO", "json")


# -------------------------------------------------------------------- probes
def test_health_unchanged(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_liveness(client):
    r = client.get("/health/live")
    assert r.status_code == 200 and r.json() == {"status": "alive"}


def test_readiness_ok(client):
    r = client.get("/health/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "model_loaded": True, "warmup_ok": True}


def test_readiness_503_when_warmup_failed(client, monkeypatch):
    import api.main

    monkeypatch.setitem(api.main.state, "ready", False)
    r = client.get("/health/ready")
    assert r.status_code == 503 and r.json()["status"] == "not_ready" and r.json()["warmup_ok"] is False
    assert client.get("/health/live").status_code == 200  # still alive


def test_readiness_503_without_model(client, monkeypatch):
    import api.main

    monkeypatch.delitem(api.main.state, "engine")
    r = client.get("/health/ready")
    assert r.status_code == 503 and r.json()["model_loaded"] is False


def test_failed_warmup_marks_not_ready(model_files, monkeypatch):
    """A model that loads but cannot run must start as not ready (and say so in /metrics)."""
    import importlib

    from fastapi.testclient import TestClient
    from prometheus_client import REGISTRY

    import api.inference
    import api.main

    def boom(self):
        raise RuntimeError("bad graph")

    monkeypatch.setenv("MODEL_PATH", model_files["onnx"])
    monkeypatch.setenv("CONFIG_PATH", model_files["config"])
    monkeypatch.setenv("DETECTOR_PATH", model_files["detector"])
    monkeypatch.setattr(api.inference.EmotionEngine, "warmup", boom)
    importlib.reload(api.main)
    with TestClient(api.main.app) as c:
        assert c.get("/health/ready").status_code == 503
        assert REGISTRY.get_sample_value("emotionvision_model_ready") == 0.0


# -------------------------------------------------------------- traceability
def test_model_info_traceability(model_files, monkeypatch):
    import importlib

    from fastapi.testclient import TestClient

    import api.main
    from api.inference import file_md5

    monkeypatch.setenv("MODEL_PATH", model_files["onnx"])
    monkeypatch.setenv("CONFIG_PATH", model_files["config"])
    monkeypatch.setenv("DETECTOR_PATH", model_files["detector"])
    monkeypatch.setenv("MODEL_VERSION", "7")
    monkeypatch.setenv("GIT_SHA", "3ef7c1c")
    importlib.reload(api.main)
    with TestClient(api.main.app) as c:
        info = c.get("/model/info").json()
    assert info["model_version"] == "7" and info["git_sha"] == "3ef7c1c"
    assert info["model_md5"] == file_md5(model_files["onnx"])
    # previous fields are still there
    assert {"model", "classes", "input_size", "onnx_path", "uncertainty_threshold", "providers"} <= set(info)

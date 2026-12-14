"""Prometheus metrics exposed by the API (/metrics + values recorded per request).

Metrics live on the process-wide default registry, so every test compares values
before/after the request instead of absolute counts.
"""

from __future__ import annotations

import pytest
from prometheus_client import REGISTRY
from prometheus_client.parser import text_string_to_metric_families

from tests.conftest import CLASSES


def value(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def post(client, path="/predict", data=None, ctype="image/png"):
    return client.post(path, files={"file": ("x.png", data, ctype)})


def test_metrics_endpoint_is_prometheus_text(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    names = {f.name for f in text_string_to_metric_families(r.text)}  # parses = valid exposition format
    for expected in ("emotionvision_http_requests", "emotionvision_http_request_duration_seconds",
                     "emotionvision_inference_stage_duration_seconds", "emotionvision_predictions",
                     "emotionvision_model_info", "emotionvision_model_ready"):
        assert expected in names, expected


def test_metrics_endpoint_hidden_from_openapi(client):
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]


def test_existing_endpoints_are_preserved(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/health", "/model/info", "/predict", "/explain"):
        assert p in paths


def test_http_requests_counted_by_route_template(client, png_bytes):
    before = value("emotionvision_http_requests_total", method="POST", route="/predict", status="200")
    n_before = value("emotionvision_http_request_duration_seconds_count", method="POST", route="/predict")
    assert post(client, data=png_bytes).status_code == 200
    assert value("emotionvision_http_requests_total", method="POST", route="/predict", status="200") == before + 1
    assert value("emotionvision_http_request_duration_seconds_count", method="POST", route="/predict") == n_before + 1


def test_unknown_paths_do_not_create_new_label_values(client):
    """Raw URLs must never become labels (unbounded cardinality)."""
    before = value("emotionvision_http_requests_total", method="GET", route="unmatched", status="404")
    for i in range(3):
        assert client.get(f"/no/such/path/{i}").status_code == 404
    assert value("emotionvision_http_requests_total", method="GET", route="unmatched", status="404") == before + 3
    assert "/no/such/path" not in client.get("/metrics").text


def test_client_errors_counted_with_status_and_reason(client):
    s415 = value("emotionvision_http_requests_total", method="POST", route="/predict", status="415")
    r415 = value("emotionvision_inference_errors_total", endpoint="predict", reason="unsupported_type")
    r_empty = value("emotionvision_inference_errors_total", endpoint="explain", reason="empty_file")
    r_dec = value("emotionvision_inference_errors_total", endpoint="predict", reason="decode_error")

    assert post(client, data=b"hello", ctype="text/plain").status_code == 415
    assert post(client, "/explain", data=b"").status_code == 400
    assert post(client, data=b"not an image").status_code == 400

    assert value("emotionvision_http_requests_total", method="POST", route="/predict", status="415") == s415 + 1
    assert value("emotionvision_inference_errors_total", endpoint="predict", reason="unsupported_type") == r415 + 1
    assert value("emotionvision_inference_errors_total", endpoint="explain", reason="empty_file") == r_empty + 1
    assert value("emotionvision_inference_errors_total", endpoint="predict", reason="decode_error") == r_dec + 1


def test_too_large_counted(client, monkeypatch):
    import api.main

    monkeypatch.setattr(api.main, "MAX_UPLOAD_MB", 0.0001)
    before = value("emotionvision_inference_errors_total", endpoint="predict", reason="too_large")
    assert post(client, data=b"\x00" * 1000).status_code == 413
    assert value("emotionvision_inference_errors_total", endpoint="predict", reason="too_large") == before + 1


def test_prediction_distribution_metrics(client, png_bytes):
    """Per-class prediction counters: the basis of the drift monitoring."""
    def snapshot():
        return {c: value("emotionvision_predictions_total", endpoint="predict", label=c) for c in CLASSES}

    before = snapshot()
    conf_before = sum(value("emotionvision_prediction_confidence_count", label=c) for c in CLASSES)
    nf_before = value("emotionvision_inference_requests_total", endpoint="predict", face_detected="false")

    body = post(client, data=png_bytes).json()
    label = body["faces"][0]["label"]

    after = snapshot()
    assert after[label] == before[label] + 1
    assert sum(after.values()) == sum(before.values()) + len(body["faces"])
    assert sum(value("emotionvision_prediction_confidence_count", label=c) for c in CLASSES) == conf_before + 1
    # random noise -> no face detected
    assert value("emotionvision_inference_requests_total", endpoint="predict", face_detected="false") == nf_before + 1


def test_uncertain_predictions_counted(client, png_bytes, monkeypatch):
    import api.main

    engine = api.main.state["engine"]
    monkeypatch.setattr(engine, "uncertainty_threshold", 1.01)  # every prediction is uncertain
    total = lambda: sum(value("emotionvision_uncertain_predictions_total", endpoint="predict", label=c)  # noqa: E731
                        for c in CLASSES)
    before = total()
    body = post(client, data=png_bytes).json()
    assert body["faces"][0]["uncertain"] is True
    assert total() == before + 1


def test_inference_stage_latencies(client, png_bytes):
    stages = ("decode", "detect", "preprocess", "model", "explain")
    before = {s: value("emotionvision_inference_stage_duration_seconds_count", stage=s) for s in stages}

    post(client, data=png_bytes)
    mid = {s: value("emotionvision_inference_stage_duration_seconds_count", stage=s) for s in stages}
    for s in ("decode", "detect", "preprocess", "model"):
        assert mid[s] == before[s] + 1, s
    assert mid["explain"] == before["explain"]  # /predict has no Grad-CAM step

    post(client, "/explain", data=png_bytes)
    assert value("emotionvision_inference_stage_duration_seconds_count", stage="explain") == mid["explain"] + 1


def test_upload_size_recorded(client, png_bytes):
    before_n = value("emotionvision_upload_size_bytes_count", endpoint="predict")
    before_sum = value("emotionvision_upload_size_bytes_sum", endpoint="predict")
    post(client, data=png_bytes)
    assert value("emotionvision_upload_size_bytes_count", endpoint="predict") == before_n + 1
    assert value("emotionvision_upload_size_bytes_sum", endpoint="predict") == before_sum + len(png_bytes)


def test_model_info_and_ready_metrics(client, model_files):
    from api.inference import file_md5

    assert value("emotionvision_model_ready") == 1.0
    assert value("emotionvision_model_info", model="dummy", version="unknown", md5=file_md5(model_files["onnx"]),
                 input_size="32", git_sha="unknown", uncertainty_threshold="0.4") == 1.0


def test_requests_in_progress_back_to_zero(client, png_bytes):
    post(client, data=png_bytes)
    assert value("emotionvision_http_requests_in_progress", method="POST") == 0


def test_reference_distribution_from_data_stats(client):
    """Baseline of the drift monitoring = class shares of reports/data_stats.json, per split."""
    import json
    from pathlib import Path

    stats = json.loads((Path(__file__).resolve().parents[1] / "reports" / "data_stats.json").read_text())
    for split, counts in stats["per_class"].items():
        total = sum(counts.values())
        shares = {c: value("emotionvision_reference_class_ratio", split=split, label=c) for c in CLASSES}
        assert sum(shares.values()) == pytest.approx(1.0)
        for c in CLASSES:
            assert shares[c] == pytest.approx(counts[c] / total)


def test_every_class_series_exists_before_any_prediction(client):
    """Zero-initialised series: a never-predicted class still counts in the distribution."""
    for c in CLASSES:
        for endpoint in ("predict", "explain"):
            assert REGISTRY.get_sample_value("emotionvision_predictions_total",
                                             {"endpoint": endpoint, "label": c}) is not None


def test_missing_baseline_does_not_block_serving(model_files, monkeypatch, tmp_path):
    import importlib

    from fastapi.testclient import TestClient

    import api.main

    for k, v in (("MODEL_PATH", model_files["onnx"]), ("CONFIG_PATH", model_files["config"]),
                 ("DETECTOR_PATH", model_files["detector"]),
                 ("REFERENCE_STATS_PATH", str(tmp_path / "missing.json"))):
        monkeypatch.setenv(k, v)
    importlib.reload(api.main)
    with TestClient(api.main.app) as c:
        assert c.get("/health/ready").status_code == 200


def test_load_reference_distribution_ignores_empty_splits(tmp_path):
    import json

    from api import metrics

    f = tmp_path / "stats.json"
    f.write_text(json.dumps({"per_class": {"x_split": {c: 0 for c in CLASSES},
                                           "y_split": {**{c: 0 for c in CLASSES}, "fear": 4, "anger": 4}}}))
    shares = metrics.load_reference_distribution(f, CLASSES)
    assert set(shares) == {"y_split"} and shares["y_split"]["fear"] == 0.5


def test_observe_prediction_records_detection_scores():
    """Faces from the detector (face_detected=True) also feed the detection-score histogram."""
    from api import metrics

    before = value("emotionvision_face_detection_score_count")
    faces = [{"label": "happiness", "confidence": 0.9, "uncertain": False, "detection_score": 0.95},
             {"label": "fear", "confidence": 0.3, "uncertain": True, "detection_score": 0.8}]
    metrics.observe_prediction("predict", {"face_detected": True, "n_faces": 2, "faces": faces})
    assert value("emotionvision_face_detection_score_count") == before + 2

"""Static validation of the monitoring stack (Prometheus, alert rules, Grafana, compose).

PromQL itself is validated by promtool in CI (`monitoring-config` job); these tests check
the consistency between the files and with the metrics the API really exposes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from prometheus_client import REGISTRY

import api.metrics  # noqa: F401  (registers the metrics)

ROOT = Path(__file__).resolve().parents[1]
MON = ROOT / "monitoring"
PROM = MON / "prometheus"
GRAFANA = MON / "grafana"
# Not exposed by api/metrics.py: Prometheus built-ins and the Linux process collector
EXTERNAL_METRICS = {"up", "ALERTS", "process_resident_memory_bytes", "process_cpu_seconds_total"}


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def exposed_metric_names() -> set[str]:
    suffixes = {"counter": ("_total", "_created"), "histogram": ("_bucket", "_count", "_sum", "_created"),
                "gauge": ("",), "info": ("_info",), "summary": ("", "_count", "_sum", "_created")}
    names = set()
    for family in REGISTRY.collect():
        for s in suffixes.get(family.type, ("",)):
            names.add(family.name + s)
    return names


def rules() -> list[dict]:
    out = []
    for f in ("recording.yml", "alerts.yml"):
        for g in load_yaml(PROM / "rules" / f)["groups"]:
            out += g["rules"]
    return out


def alerts() -> dict[str, dict]:
    return {r["alert"]: r for r in rules() if "alert" in r}


def dashboards() -> dict[str, dict]:
    return {p.name: json.loads(p.read_text(encoding="utf-8")) for p in (GRAFANA / "dashboards").glob("*.json")}


def all_exprs() -> list[str]:
    exprs = [r["expr"] for r in rules()]
    for d in dashboards().values():
        exprs += [t["expr"] for p in d["panels"] for t in p.get("targets", [])]
    return exprs


METRIC_RE = re.compile(
    r"\b((?:emotionvision|process)_[a-z0-9_]+|up|ALERTS)\b"   # metric name ...
    r"(?=\s*[{\[)]|\s*$|\s*(?:or|and|/|-|\*|>|<|=))"           # ... followed by a selector/range/operator
)


# --------------------------------------------------------------- Prometheus
def test_prometheus_scrapes_the_api_service():
    cfg = load_yaml(PROM / "prometheus.yml")
    job = next(j for j in cfg["scrape_configs"] if j["job_name"] == "emotionvision-api")
    assert job["metrics_path"] == "/metrics"
    target = job["static_configs"][0]["targets"][0]
    service, port = target.split(":")
    compose = load_yaml(ROOT / "docker-compose.yml")
    assert service in compose["services"]
    assert any(str(p).split(":")[-1] == port for p in compose["services"][service]["ports"])


def test_metrics_route_exists_in_api(client):
    assert client.get("/metrics").status_code == 200


def test_rule_files_exist_and_parse():
    cfg = load_yaml(PROM / "prometheus.yml")
    for pattern in cfg["rule_files"]:
        files = list(PROM.glob(pattern))
        assert files, pattern
        for f in files:
            for g in load_yaml(f)["groups"]:
                assert g["name"] and g["rules"]
                for r in g["rules"]:
                    assert r["expr"].strip() and (("record" in r) ^ ("alert" in r))


def test_every_metric_used_is_exposed_or_recorded():
    exposed = exposed_metric_names() | EXTERNAL_METRICS
    recorded = {r["record"] for r in rules() if "record" in r}
    used, used_recorded = set(), set()
    for expr in all_exprs():
        used |= set(METRIC_RE.findall(expr))
        used_recorded |= set(re.findall(r"emotionvision:[a-z0-9_:]+", expr))
    assert used, "no metric found in the expressions"
    assert not used - exposed, f"unknown metrics: {sorted(used - exposed)}"
    assert not used_recorded - recorded, f"unknown recording rules: {sorted(used_recorded - recorded)}"


def test_recording_rules_follow_naming_convention():
    for r in rules():
        if "record" in r:
            assert re.fullmatch(r"emotionvision:[a-z0-9_]+:[a-z0-9_]+", r["record"]), r["record"]


@pytest.mark.parametrize("name", ["EmotionVisionApiDown", "EmotionVisionHighErrorRate", "EmotionVisionHighLatency",
                                  "EmotionVisionPredictionDistributionShift", "EmotionVisionModelNotReady"])
def test_required_alerts_exist(name):
    assert name in alerts()


def test_alerts_are_well_formed():
    for name, a in alerts().items():
        assert name.startswith("EmotionVision")
        assert a["labels"]["severity"] in {"critical", "warning"}
        assert a["labels"]["category"]
        assert a["annotations"]["summary"] and a["annotations"]["description"]
        assert "$value" not in json.dumps(a["annotations"]), "keep annotations deterministic"


def test_drift_alert_says_it_is_not_confirmed_drift():
    a = alerts()["EmotionVisionPredictionDistributionShift"]
    assert "NOT confirmed input data drift" in a["annotations"]["description"]
    assert a["labels"]["category"] == "prediction_shift"


def render(template: str, labels: dict) -> str:
    return re.sub(r"\{\{\s*\$labels\.(\w+)\s*\}\}", lambda m: str(labels[m.group(1)]), template)


def test_promtool_unit_tests_match_the_rules():
    """promtool compares labels and annotations exactly: check the expectations offline."""
    spec = load_yaml(PROM / "tests" / "alerts_test.yml")
    for f in spec["rule_files"]:
        assert (PROM / "tests" / f).resolve().exists(), f
    known, tested = alerts(), set()
    for test in spec["tests"]:
        for case in test.get("alert_rule_test", []):
            rule = known[case["alertname"]]
            tested.add(case["alertname"])
            for exp in case["exp_alerts"]:
                assert rule["labels"].items() <= exp["exp_labels"].items(), case["alertname"]
                rendered = {k: render(v, exp["exp_labels"]) for k, v in rule["annotations"].items()}
                assert rendered == exp["exp_annotations"], case["alertname"]
    assert {"EmotionVisionApiDown", "EmotionVisionHighErrorRate", "EmotionVisionHighLatency",
            "EmotionVisionPredictionDistributionShift"} <= tested


# ------------------------------------------------------------------ Grafana
def test_grafana_datasource_and_provider():
    ds = load_yaml(GRAFANA / "provisioning" / "datasources" / "prometheus.yml")["datasources"][0]
    assert ds["type"] == "prometheus" and ds["url"] == "http://prometheus:9090" and ds["uid"] == "prometheus"
    provider = load_yaml(GRAFANA / "provisioning" / "dashboards" / "emotionvision.yml")["providers"][0]
    grafana = load_yaml(ROOT / "docker-compose.yml")["services"]["grafana"]
    mounts = {v.split(":")[1]: v.split(":")[0] for v in grafana["volumes"] if v.startswith("./")}
    assert mounts[provider["options"]["path"]] == "./monitoring/grafana/dashboards"
    assert mounts["/etc/grafana/provisioning"] == "./monitoring/grafana/provisioning"
    home = grafana["environment"]["GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH"]
    assert (GRAFANA / "dashboards" / Path(home).name).exists()


def test_dashboards_are_consistent():
    boards = dashboards()
    assert set(boards) == {"emotionvision-api.json", "emotionvision-model.json"}
    assert len({d["uid"] for d in boards.values()}) == len(boards)
    for name, d in boards.items():
        variables = {v["name"] for v in d["templating"]["list"]}
        ids = [p["id"] for p in d["panels"]]
        assert len(ids) == len(set(ids)), name
        for p in d["panels"]:
            assert p["gridPos"]["x"] + p["gridPos"]["w"] <= 24, (name, p["title"])
            if p["type"] in ("row", "text"):
                continue
            assert p["datasource"]["uid"] == "prometheus", (name, p["title"])
            assert p["targets"], (name, p["title"])
            for t in p["targets"]:
                assert t["expr"].strip() and t["datasource"]["uid"] == "prometheus"
                used_vars = set(re.findall(r"\$(\w+)", t["expr"])) - {"__rate_interval", "__interval"}
                assert used_vars <= variables, (name, p["title"], used_vars - variables)


def test_dashboards_cover_the_required_signals():
    exprs = " ".join(all_exprs())
    for metric in ("emotionvision_http_requests_total", "emotionvision_http_request_duration_seconds_bucket",
                   "emotionvision_inference_stage_duration_seconds_bucket", "emotionvision_predictions_total",
                   "emotionvision_prediction_confidence_bucket", "emotionvision_face_detection_score_bucket",
                   "emotionvision_reference_class_ratio", "emotionvision_inference_errors_total"):
        assert metric in exprs, metric
    model = dashboards()["emotionvision-model.json"]
    note = next(p for p in model["panels"] if p["type"] == "text")["options"]["content"]
    assert "does not confirm" in note.lower() or "not confirm" in note.lower()


# ------------------------------------------------------------------ compose
def test_compose_monitoring_services():
    services = load_yaml(ROOT / "docker-compose.yml")["services"]
    assert {"api", "frontend", "prometheus", "grafana"} <= set(services)
    for name in ("prometheus", "grafana"):
        img = services[name]["image"]
        assert ":" in img and not img.endswith(":latest"), f"{name} image must be pinned"
        for v in services[name]["volumes"]:
            src = v.split(":")[0]
            if src.startswith("./"):
                assert (ROOT / src).exists(), src
    # existing services unchanged in their wiring
    assert services["frontend"]["environment"]["API_URL"] == "http://api:8000"
    assert services["frontend"]["depends_on"]["api"]["condition"] == "service_healthy"


def test_api_image_ships_the_drift_baseline():
    dockerfile = (ROOT / "docker" / "api.Dockerfile").read_text(encoding="utf-8")
    assert "COPY reports/data_stats.json reports/" in dockerfile
    assert "reports" not in (ROOT / ".dockerignore").read_text(encoding="utf-8").split()

# Monitoring (Prometheus + Grafana)

```
FastAPI /metrics ──scrape 15s──► Prometheus :9090 ──► recording rules + alerts
 (api/metrics.py)                     │
                                      └──► Grafana :3000 (provisioned data source + dashboards)
```

Start everything with `docker compose up -d`, then open:

| URL | What |
|---|---|
| http://localhost:3000 | Grafana (`admin` / `admin` by default; set `GRAFANA_ADMIN_PASSWORD`) — folder *EmotionVision* |
| http://localhost:9090/alerts | Prometheus alerts (pending / firing) |
| http://localhost:9090/targets | scrape status of `emotionvision-api` |
| http://localhost:8000/metrics | raw metrics exposed by the API |

## Files

| Path | Role |
|---|---|
| `prometheus/prometheus.yml` | scrape config (`api:8000/metrics`, job `emotionvision-api`) |
| `prometheus/rules/recording.yml` | pre-computed ratios, p95 latencies, prediction shares, drift score |
| `prometheus/rules/alerts.yml` | availability, errors, latency, prediction-shift alerts |
| `prometheus/tests/alerts_test.yml` | `promtool test rules` unit tests (run in CI) |
| `grafana/provisioning/` | data source (uid `prometheus`) + dashboard provider |
| `grafana/dashboards/*.json` | *EmotionVision - API & Inference*, *EmotionVision - Model Monitoring* |

## Metrics (api/metrics.py)

- **HTTP**: `emotionvision_http_requests_total{method,route,status}`, `..._http_request_duration_seconds`,
  `..._http_requests_in_progress`. `route` is the route template (unknown paths -> `unmatched`).
- **Inference**: `..._inference_stage_duration_seconds{stage=decode|detect|preprocess|model|explain}`,
  `..._inference_requests_total{endpoint,face_detected}`, `..._inference_errors_total{endpoint,reason}`,
  `..._upload_size_bytes`, `..._faces_per_request`.
- **Model outputs**: `..._predictions_total{endpoint,label}`, `..._prediction_confidence{label}`,
  `..._uncertain_predictions_total`, `..._face_detection_score`.
- **Model / baseline**: `..._model_info{model,version,md5,git_sha,...}`, `..._model_ready`,
  `..._reference_class_ratio{split,label}` (from `reports/data_stats.json`).

## Alerts

| Alert | Condition | Severity |
|---|---|---|
| EmotionVisionApiDown | scrape fails for 1 min | critical |
| EmotionVisionApiTargetMissing | no `emotionvision-api` target for 5 min | critical |
| EmotionVisionModelNotReady | `model_ready == 0` for 2 min | critical |
| EmotionVisionHighErrorRate | 5xx > 5 % of the application traffic for 5 min | critical |
| EmotionVisionHighClientErrorRate | 4xx > 25 % of /predict + /explain for 10 min | warning |
| EmotionVisionHighLatency / CriticalLatency | p95 of /predict or /explain > 1 s (10 min) / > 2.5 s (5 min) | warning / critical |
| EmotionVisionSlowModelInference | p95 of the ONNX stage > 250 ms for 10 min | warning |
| EmotionVisionPredictionDistributionShift | TVD vs baseline > 0.25 over 1 h, >= 200 predictions, for 30 min | warning |
| EmotionVisionHighUncertainRate | > 40 % uncertain predictions over 1 h | warning |
| EmotionVisionHighNoFaceRate | > 50 % of requests without a detected face over 1 h | warning |

Probe and scrape routes (`/health*`, `/metrics`) are excluded from the error ratios. Alerts are evaluated by
Prometheus and shown in Prometheus and on the dashboards; no Alertmanager (notifications) is configured.

## Prediction distribution shift vs. data drift

- **Baseline**: the class distribution of the *labelled* dataset, `reports/data_stats.json` (DVC `prepare`
  output, copied into the API image and exposed as `emotionvision_reference_class_ratio`). Alerts use the
  `test` split; the dashboard lets you pick `train`, `val` or `test`.
- **Score**: total variation distance `0.5 * Σ |live share − baseline share|` over the 7 classes
  (0 = identical, 1 = disjoint), plus a per-class live/baseline ratio.
- **What it means**: the model's **outputs** changed. That can come from a different population of users
  (a webcam demo produces many smiles), from real input drift (lighting, camera, resolution), or from a model
  problem. It is **not** confirmed input data drift: images are not stored (privacy by design) and no
  ground-truth labels are collected, so drift must be confirmed by reviewing samples or labelling new data.
- **Input-side proxies** available today: no-face ratio and face-detection score (YuNet).

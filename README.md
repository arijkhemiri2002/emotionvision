# EmotionVision MLOps

Facial expression recognition (7 classes) with transfer learning, Grad-CAM explainability,
ONNX optimization and a full MLOps pipeline: DVC, MLflow, Prefect, FastAPI, Streamlit, Docker,
Prometheus/Grafana and GitHub Actions.

**Classes:** neutral, happiness, surprise, sadness, anger, disgust, fear
**Data:** FER2013 images + FER+ labels (10 annotators per image, majority vote)
**Champion model:** EfficientNet-B0 (224 px), test accuracy **86.5 %**, macro-F1 **0.767**;
ONNX Runtime is **6× faster** than PyTorch on CPU (`reports/benchmark.md`).

> Predicts the visible facial *expression*, not a person's internal emotional state.
> Datasets are for non-commercial research/education only and are **not redistributed** in this repository.

---

## Architecture

```
 Kaggle GPU notebook ──train.py──► MLflow (DagsHub): runs + Model Registry (alias "champion")
                                          │
 DVC pipeline:  data/raw ─prepare─► data/processed ─export─► models/emotionvision.onnx
                                                    ├─benchmark─► reports/benchmark.json
                                                    └─explain──► reports/figures/gradcam_examples.png
 Prefect flow:  orchestrates DVC + training + MLflow evaluation + conditional promotion

 docker compose:
   Streamlit :8501 ──HTTP──► FastAPI :8000 (YuNet face detection + ONNX Runtime + Grad-CAM)
                                  │ /metrics
                      Prometheus :9090 (rules + alerts) ──► Grafana :3000 (dashboards)
```

---

## Getting started

### Prerequisites

| Tool | Needed for |
|---|---|
| Git | cloning the repository |
| Python 3.11+ | local development, DVC, tests, Prefect (the Docker images use Python 3.11) |
| Docker Desktop (with Compose v2) | running the full stack |
| DagsHub account + token | `dvc pull` (data, model) and the MLflow server |
| Kaggle API token (optional) | downloading the raw dataset from scratch |

### 1. Clone and create the environment

```bash
git clone https://github.com/arijkhemiri2002/emotionvision.git
cd emotionvision

python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Linux / macOS:          source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Get the model and the data (DVC)

The model and the datasets are not in Git: they are versioned with DVC on DagsHub.
Configure your DagsHub token once (it is stored in `.dvc/config.local`, which Git ignores):

```bash
dvc remote modify origin --local access_key_id <DAGSHUB_TOKEN>
dvc remote modify origin --local secret_access_key <DAGSHUB_TOKEN>

dvc pull export        # champion model only: enough to run the application
dvc pull               # everything: raw + processed data, models (needed for training / pipeline)
```

Without DagsHub access, rebuild the data from the sources (Kaggle token required):
`python -m src.data.download` then `dvc repro prepare`.

Check that the model is there: `models/emotionvision.onnx` and `models/model_config.json`.

### 3a. Start the whole project with Docker (recommended)

Start Docker Desktop, then:

```bash
docker compose up -d --build      # api, frontend, prometheus, grafana
docker compose ps                 # wait until api and frontend are "healthy" (~30 s)
```

| Service | URL |
|---|---|
| **Streamlit application** | http://localhost:8501 |
| FastAPI (Swagger docs) | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 (alerts: `/alerts`, targets: `/targets`) |
| Grafana | http://localhost:3000 — login `admin` / `admin`, folder *EmotionVision* |

```bash
docker compose logs -f api        # follow the API logs (JSON, one line per request)
docker compose down               # stop (add -v to also delete Prometheus/Grafana data)
```

Optional settings (environment variables or a `.env` file next to `docker-compose.yml`):
`GRAFANA_ADMIN_PASSWORD`, `GIT_SHA`, `MODEL_VERSION`, `LOG_LEVEL`, `LOG_FORMAT` (`json` | `text`).
`GIT_SHA` and `MODEL_VERSION` are shown by `/model/info` and the Grafana *Served model* panel; CI fills them
automatically (commit sha, champion version read from the MLflow registry). Locally, for example:
`GIT_SHA=$(git rev-parse --short HEAD) MODEL_VERSION=2 docker compose up -d --build`.

### 3b. Or start the API and the frontend locally (without Docker)

Two terminals, environment activated, from the project root:

```bash
# terminal 1 - API
uvicorn api.main:app --reload --port 8000

# terminal 2 - frontend (talks to http://localhost:8000 by default, override with API_URL)
streamlit run app/streamlit_app.py
```

Then open http://localhost:8501. Prometheus and Grafana are only provided by the Docker setup.

### 4. Try it

- In the Streamlit app: upload a photo with faces, use the webcam, or put a few images in `app/examples/`.
- From the command line:

```bash
curl http://localhost:8000/health/ready
curl -X POST "http://localhost:8000/predict" -F "file=@photo.jpg;type=image/jpeg"
curl -X POST "http://localhost:8000/explain" -F "file=@photo.jpg;type=image/jpeg"   # + Grad-CAM heatmaps
```

### Troubleshooting

| Symptom | Fix |
|---|---|
| `docker compose build` fails on `COPY models/emotionvision.onnx` | the model was not pulled: `dvc pull export` |
| `failed to connect to the docker API` | Docker Desktop is not running |
| `port is already allocated` (8000, 8501, 9090, 3000) | stop the program using the port, or change the left side of `ports:` in `docker-compose.yml` |
| Streamlit shows "API offline" | the API is still starting (`docker compose ps`) or `API_URL` is wrong |
| `dvc pull` fails with 401/403 | DagsHub token missing or wrong (step 2) |

---

## API

| Endpoint | Description |
|---|---|
| `POST /predict` | faces + expression + probabilities per face (`max_faces`, default 5) |
| `POST /explain` | same + Grad-CAM heatmap (base64 PNG) per face |
| `GET /model/info` | model, classes, input size, version, ONNX md5 (= `dvc.lock`), git sha |
| `GET /health` | basic health (used by the frontend) |
| `GET /health/live`, `GET /health/ready` | liveness / readiness (503 until the model warm-up succeeded) |
| `GET /metrics` | Prometheus metrics |

Accepted images: jpg, png, webp, bmp, up to 8 MB (`MAX_UPLOAD_MB`). Images are processed in memory and never stored.

---

## ML pipeline

### DVC stages

```bash
dvc repro prepare      # FER2013 + FER+ votes -> data/processed (train/val/test PNG) + data_stats.json
dvc repro export       # champion from the MLflow registry -> models/emotionvision.onnx (+ checks vs PyTorch)
dvc repro benchmark    # PyTorch vs ONNX FP32 vs ONNX INT8 -> reports/benchmark.json
dvc repro explain      # Grad-CAM examples -> reports/figures/gradcam_examples.png
dvc status             # what is out of date
```

`export` needs the MLflow credentials below, because it downloads the champion from the registry.

### Training and model registry (MLflow)

Training runs on Kaggle (GPU) with [notebooks/train_kaggle.ipynb](notebooks/train_kaggle.ipynb) and is
tracked on DagsHub MLflow. Locally:

```bash
# Linux / macOS (PowerShell: $env:MLFLOW_TRACKING_URI="...")
export MLFLOW_TRACKING_URI=https://dagshub.com/<owner>/emotionvision.mlflow
export MLFLOW_TRACKING_USERNAME=<user>
export MLFLOW_TRACKING_PASSWORD=<DAGSHUB_TOKEN>

python -m src.training.train --model efficientnet_b0 --output-dir runs/my_run   # GPU recommended
python -m src.models.promote --run-name efficientnet_b0_224                     # make a run the champion
dvc repro export benchmark explain                                              # rebuild deployment files
```

Without `MLFLOW_TRACKING_URI`, MLflow stores runs in a local `./mlflow.db`.

---

## Orchestration (Prefect)

`src/orchestration/flow.py` orchestrates the existing tools; it does not replace them:
DVC for data (`dvc pull`, `dvc repro prepare`, `dvc status`), `src/training/train.py` for training,
MLflow for tracking and the Model Registry (`src/models/promote.py`).

```
snapshot -> [pull data] -> prepare (DVC) -> DVC status -> [train candidate] -> evaluate candidate
         -> fetch champion -> promotion gate -> [promote] -> log pipeline run (MLflow)
```

```bash
# Optional: Prefect UI at http://127.0.0.1:4200 (otherwise a temporary local server is used)
prefect server start
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api     # in another terminal

python -m src.orchestration.flow                                      # data checks only (default)
python -m src.orchestration.flow --candidate-run-name efficientnet_b0_224   # gate a Kaggle-trained run (dry run)
python -m src.orchestration.flow --candidate-run-id <run_id> --promote      # promote if the gate passes
python -m src.orchestration.flow --train --train-arg epochs=1 --train-arg max_batches=5   # local smoke training
python -m src.orchestration.flow --serve --cron "0 3 * * 1"           # deployment, runnable from the UI
```

Configuration and safety (`pipeline` section of `params.yaml`, overridable by flow parameters):

- `train: false` — nothing is trained unless asked; the API and the images never import the pipeline.
- Candidate runs write to `runs/prefect/<run>/` (`train.py --output-dir`), never to `models/`.
- `promote: false` — dry run by default. A candidate is promoted only if **all** `promotion` criteria pass:
  test macro-F1 and accuracy above minimums, validation macro-F1 gain over the champion, and no test
  macro-F1 regression beyond the tolerance.
- The deployment stages (`export`, `benchmark`, `explain`) are only reported by `dvc status`, never run:
  after a promotion, deploy deliberately with `dvc repro export benchmark explain`.
- Each run logs a `pipeline_<flow run>` MLflow run: git sha, `dvc.lock` / `params.yaml` hashes, compared
  metrics and the decision (`promotion_decision.json`).

---

## Monitoring (Prometheus + Grafana)

Started automatically by `docker compose up`. Prometheus scrapes the API `/metrics` every 15 s;
Grafana is provisioned with two dashboards:

- **EmotionVision - API & Inference**: availability, traffic, errors, latency, time per inference stage.
- **EmotionVision - Model Monitoring**: predicted class distribution vs the `data_stats.json` baseline
  (drift score), confidence, uncertain predictions, face detection.

Alerts: API down, model not ready, 5xx > 5 %, p95 latency > 1 s / 2.5 s, prediction-distribution shift,
uncertain and no-face rates. A prediction-distribution shift means the model *outputs* changed; it is
**not** confirmed input data drift. Details: [monitoring/README.md](monitoring/README.md).

---

## Tests and CI/CD

```bash
pytest            # 121 tests: data, models, CAM, API, metrics, logging, monitoring config, Prefect flow
ruff check .
```

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)), on pushes and pull requests to `main`:
**lint** → **tests** and **monitoring config** (`promtool check config` + `promtool test rules`,
`docker compose config`). On `main` only: pull the champion model with DVC, build the images, smoke-test
the whole stack (API, frontend, Prometheus scraping, Grafana dashboards) and push the images to GHCR.

---

## Project structure

```
emotionvision/
├── api/                    # FastAPI: endpoints, ONNX inference, Prometheus metrics, JSON logging
├── app/                    # Streamlit frontend (upload, webcam, examples, dashboard)
├── src/
│   ├── data/               # download, prepare (DVC stage)
│   ├── models/             # model factory, ONNX export, benchmark, promotion
│   ├── training/           # training loop + MLflow logging
│   ├── evaluation/         # metrics, confusion matrix
│   ├── explain/            # Grad-CAM
│   └── orchestration/      # Prefect flow + promotion gate
├── monitoring/
│   ├── prometheus/         # scrape config, recording rules, alerts, promtool tests
│   └── grafana/            # provisioned data source + dashboards
├── docker/                 # api.Dockerfile, frontend.Dockerfile
├── notebooks/              # Kaggle training notebook
├── tests/                  # pytest
├── data/                   # raw/ + processed/ (DVC)
├── models/                 # champion ONNX + config (DVC), YuNet face detector (Git)
├── reports/                # metrics, benchmark, figures (DVC outputs)
├── docker-compose.yml
├── dvc.yaml / dvc.lock
└── params.yaml             # data, training, export and pipeline (Prefect) parameters
```

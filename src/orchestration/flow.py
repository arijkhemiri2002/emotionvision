"""Prefect orchestration of the EmotionVision training pipeline.

Prefect orchestrates; it does not replace the existing tools:
    data       -> DVC (`dvc pull`, `dvc repro prepare`, `dvc status`)
    training   -> src/training/train.py (unchanged training code, isolated --output-dir)
    tracking   -> MLflow (training runs + one `pipeline_*` run with the promotion decision)
    promotion  -> src/models/promote.py (MLflow Model Registry alias `champion`)

Task graph (sequential, each step needs the previous one):

    snapshot -> [pull_data] -> prepare_data -> check_dvc_pipeline
             -> [train_candidate] -> evaluate_candidate -> fetch_champion
             -> decide_promotion -> [promote_candidate] -> log_pipeline_run

Safety rules:
- Training only runs with train=True (never at application startup; the API and the
  Docker images do not import this module).
- The deployed champion files (models/emotionvision.onnx, champion.pt, model_config.json)
  are never written: candidate runs write to runs/prefect/<run>/ and the `export`,
  `benchmark` stages are never reproduced here. After a promotion, deployment stays a
  manual, reviewed step: `dvc repro export benchmark explain`.
- promote=False (default) is a dry run: the decision is computed and logged, the registry
  is not modified.

Usage:
    python -m src.orchestration.flow                                   # data checks only
    python -m src.orchestration.flow --candidate-run-name efficientnet_b0_224   # evaluate a Kaggle run
    python -m src.orchestration.flow --train --train-arg epochs=2 --train-arg max_batches=5
    python -m src.orchestration.flow --candidate-run-id <id> --promote
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any

import yaml
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from prefect.runtime import flow_run

from src.orchestration.promotion import REQUIRED_METRICS, Decision, PromotionCriteria, decide

ROOT = Path(__file__).resolve().parents[2]
DEPLOYMENT_STAGES = ("export", "benchmark", "explain")
DEFAULTS: dict[str, Any] = {
    "experiment": "emotionvision",
    "registered_model": "emotionvision",
    "pull_data": False,
    "train": False,
    "train_overrides": {},
    "runs_dir": "runs/prefect",
    "promote": False,
    "promotion": {},
}


class CommandError(RuntimeError):
    pass


# ------------------------------------------------------------------ helpers
def load_config(path: str | Path = "params.yaml") -> dict[str, Any]:
    """`pipeline` section of params.yaml merged over DEFAULTS (+ the train defaults)."""
    params = yaml.safe_load((ROOT / path).read_text())
    cfg = {**DEFAULTS, **(params.get("pipeline") or {})}
    cfg["criteria"] = PromotionCriteria.from_dict(cfg.get("promotion"))
    cfg["train_defaults"] = params.get("train", {})
    return cfg


def run_command(cmd: list[str], logger=None, tail: int = 30) -> str:
    """Run a command from the repo root, stream its output to the Prefect log, raise on failure."""
    log = logger or get_run_logger()
    log.info("$ %s", " ".join(cmd))
    last: deque[str] = deque(maxlen=tail)
    lines: list[str] = []
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as proc:
        for line in proc.stdout:
            line = line.rstrip()
            lines.append(line)
            last.append(line)
            log.info("  %s", line)
    if proc.returncode != 0:
        raise CommandError(f"{cmd[:4]} exited with {proc.returncode}:\n" + "\n".join(last))
    return "\n".join(lines)


def dvc(*args: str) -> list[str]:
    return [sys.executable, "-m", "dvc", *args]


def train_command(run_name: str, output_dir: str, overrides: dict[str, Any]) -> list[str]:
    cmd = [sys.executable, "-m", "src.training.train", "--run-name", run_name, "--output-dir", output_dir]
    for key, value in (overrides or {}).items():
        flag = "--" + key.replace("_", "-")
        if flag in ("--output-dir", "--run-name", "--register"):
            raise ValueError(f"'{key}' is managed by the pipeline and cannot be overridden")
        if isinstance(value, bool):
            cmd.append(flag if value else "--no-" + key.replace("_", "-"))
        else:
            cmd += [flag, str(value)]
    return cmd


def mlflow_client():
    from mlflow.tracking import MlflowClient

    return MlflowClient()


def _md5(path: Path) -> str | None:
    return hashlib.md5(path.read_bytes()).hexdigest() if path.exists() else None


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --------------------------------------------------------------------- tasks
@task(name="snapshot-environment", cache_policy=NO_CACHE)
def snapshot_environment() -> dict[str, Any]:
    """What this run depends on, logged to MLflow for reproducibility."""
    snap = {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "params_md5": _md5(ROOT / "params.yaml"),
        "dvc_lock_md5": _md5(ROOT / "dvc.lock"),
        "python": sys.version.split()[0],
    }
    get_run_logger().info("environment: %s", snap)
    return snap


@task(name="pull-data", retries=2, retry_delay_seconds=30, cache_policy=NO_CACHE)
def pull_data() -> None:
    """Download the DVC-tracked raw data (network: retried)."""
    run_command(dvc("pull", "data/raw.dvc"))


@task(name="prepare-data", cache_policy=NO_CACHE)
def prepare_data() -> None:
    """DVC `prepare` stage: DVC skips it when data/raw and the code are unchanged."""
    run_command(dvc("repro", "prepare"))


@task(name="check-dvc-pipeline", cache_policy=NO_CACHE)
def check_dvc_pipeline() -> list[str]:
    """`dvc status` of the whole pipeline. Reports stale stages; never reproduces the
    deployment stages (export/benchmark rewrite files under models/)."""
    log = get_run_logger()
    out = run_command(dvc("status", "--json"), logger=log)
    start = out.find("{")
    status = json.loads(out[start:]) if start >= 0 else {}
    stale = sorted({k.split(":")[-1] for k in status})
    if stale:
        log.warning("stale DVC stages: %s", stale)
        if set(stale) & set(DEPLOYMENT_STAGES):
            log.warning("deployment artifacts are out of date; they are NOT rebuilt automatically. "
                        "Review, then run: dvc repro export benchmark explain")
    else:
        log.info("DVC pipeline up to date")
    return stale


@task(name="train-candidate", cache_policy=NO_CACHE)
def train_candidate(run_name: str, runs_dir: str, overrides: dict[str, Any]) -> dict[str, Any]:
    """Existing training script, isolated in runs_dir/<run_name> (no retries: expensive)."""
    out_dir = Path(runs_dir) / run_name
    run_command(train_command(run_name, out_dir.as_posix(), overrides))
    summary_path = ROOT / out_dir / "run_summary.json"
    if not summary_path.exists():
        raise CommandError(f"training finished without {summary_path}")
    return json.loads(summary_path.read_text())


@task(name="evaluate-candidate", retries=3, retry_delay_seconds=10, cache_policy=NO_CACHE)
def evaluate_candidate(run_id: str | None, run_name: str | None, experiment: str) -> dict[str, Any]:
    """Test/validation metrics of the candidate, as computed on the held-out sets by train.py
    and stored in MLflow (works for local and Kaggle runs alike)."""
    from src.models.promote import find_run

    run = find_run(mlflow_client(), run_name=run_name, run_id=run_id, experiment=experiment)
    metrics = {k: run.data.metrics.get(k) for k in REQUIRED_METRICS}
    get_run_logger().info("candidate %s (%s): %s", run.info.run_name, run.info.run_id, metrics)
    return {"run_id": run.info.run_id, "run_name": run.info.run_name, "metrics": metrics}


@task(name="fetch-champion", retries=3, retry_delay_seconds=10, cache_policy=NO_CACHE)
def fetch_champion(model_name: str) -> dict[str, Any] | None:
    from src.models.promote import get_champion

    client = mlflow_client()
    mv = get_champion(client, model_name)
    if mv is None:
        get_run_logger().warning("no champion registered for '%s': absolute criteria only", model_name)
        return None
    run = client.get_run(mv.run_id)
    metrics = {k: run.data.metrics.get(k) for k in REQUIRED_METRICS}
    get_run_logger().info("champion v%s (run %s): %s", mv.version, mv.run_id, metrics)
    return {"version": str(mv.version), "run_id": mv.run_id, "metrics": metrics}


@task(name="decide-promotion", cache_policy=NO_CACHE)
def decide_promotion(candidate: dict, champion: dict | None, criteria: PromotionCriteria) -> Decision:
    decision = decide(candidate["metrics"], champion["metrics"] if champion else None, criteria,
                      candidate_run_id=candidate["run_id"], champion_run_id=champion["run_id"] if champion else None)
    log = get_run_logger()
    for c in decision.checks:
        log.info("  [%s] %s: %s", "PASS" if c.passed else "FAIL", c.name, c.detail)
    log.info(decision.summary())
    return decision


@task(name="promote-candidate", retries=2, retry_delay_seconds=10, cache_policy=NO_CACHE)
def promote_candidate(run_id: str, model_name: str) -> str:
    from src.models.promote import promote_run

    version = promote_run(mlflow_client(), run_id, model_name)
    get_run_logger().info("%s v%s is now 'champion'. Deployment is manual: dvc repro export benchmark explain",
                          model_name, version)
    return version


@task(name="log-pipeline-run", retries=2, retry_delay_seconds=10, cache_policy=NO_CACHE)
def log_pipeline_run(experiment: str, result: dict[str, Any], criteria: PromotionCriteria) -> str:
    """One MLflow run per pipeline execution: inputs, compared metrics and the decision."""
    import mlflow

    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"pipeline_{result['flow_run_name']}") as run:
        env = result["environment"]
        mlflow.set_tags({"pipeline": "prefect", "prefect_flow_run": result["flow_run_name"],
                         "git_sha": env["git_sha"], "git_dirty": str(env["git_dirty"]),
                         "decision": result["decision"]["summary"] if result["decision"] else "no candidate",
                         "promoted": str(result["promoted_version"] is not None)})
        mlflow.log_params({"trained": result["trained"], "promote_enabled": result["promote_enabled"],
                           "dvc_lock_md5": env["dvc_lock_md5"], "params_md5": env["params_md5"],
                           "stale_dvc_stages": ",".join(result["stale_stages"]) or "none",
                           **{f"criteria_{k}": v for k, v in vars(criteria).items()}})
        for role in ("candidate", "champion"):
            info = result.get(role)
            if info:
                mlflow.set_tag(f"{role}_run_id", info["run_id"])
                mlflow.log_metrics({f"{role}_{k}": v for k, v in info["metrics"].items() if v is not None})
        if result["decision"]:
            mlflow.log_dict(result["decision"], "promotion_decision.json")
        return run.info.run_id


# ---------------------------------------------------------------------- flow
@flow(name="emotionvision-training-pipeline", log_prints=True)
def training_pipeline(config_path: str = "params.yaml", train: bool | None = None,
                      candidate_run_id: str | None = None, candidate_run_name: str | None = None,
                      promote: bool | None = None, pull: bool | None = None, run_dvc: bool = True,
                      train_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Flow parameters override the `pipeline` section of params.yaml."""
    log = get_run_logger()
    cfg = load_config(config_path)
    train = cfg["train"] if train is None else train
    promote = cfg["promote"] if promote is None else promote
    pull = cfg["pull_data"] if pull is None else pull
    overrides = {**cfg["train_overrides"], **(train_overrides or {})}
    if train and (candidate_run_id or candidate_run_name):
        raise ValueError("Use either train=True or an existing candidate run, not both")
    name = flow_run.get_name() or "local"

    result: dict[str, Any] = {"flow_run_name": name, "trained": train, "promote_enabled": promote,
                              "stale_stages": [], "candidate": None, "champion": None,
                              "decision": None, "promoted_version": None}
    result["environment"] = snapshot_environment()

    if run_dvc:
        if pull:
            pull_data()
        prepare_data()
        result["stale_stages"] = check_dvc_pipeline()

    if train:
        summary = train_candidate(f"candidate_{name}", cfg["runs_dir"], overrides)
        candidate_run_id = summary["run_id"]

    if not (candidate_run_id or candidate_run_name):
        log.info("No candidate (train=False and no candidate run given): data checks only.")
        return result

    candidate = evaluate_candidate(candidate_run_id, candidate_run_name, cfg["experiment"])
    champion = fetch_champion(cfg["registered_model"])
    decision = decide_promotion(candidate, champion, cfg["criteria"])
    result.update(candidate=candidate, champion=champion, decision=decision.as_dict())

    if decision.promote and promote:
        result["promoted_version"] = promote_candidate(candidate["run_id"], cfg["registered_model"])
    elif decision.promote:
        log.info("Dry run (promote=False): the candidate qualifies but the registry is unchanged.")

    try:
        result["pipeline_run_id"] = log_pipeline_run(cfg["experiment"], result, cfg["criteria"])
    except Exception as e:  # the decision is already taken; do not fail the flow on tracking issues
        log.warning("could not log the pipeline run to MLflow: %s", e)
    return result


# ----------------------------------------------------------------------- CLI
def _parse_overrides(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--train-arg expects key=value, got '{item}'")
        out[key.strip()] = yaml.safe_load(value)   # "2" -> 2, "true" -> True
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="EmotionVision Prefect pipeline")
    p.add_argument("--config", default="params.yaml")
    p.add_argument("--train", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--candidate-run-id")
    p.add_argument("--candidate-run-name")
    p.add_argument("--promote", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--pull", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--skip-dvc", action="store_true", help="skip dvc pull/repro prepare/status")
    p.add_argument("--train-arg", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--serve", action="store_true", help="register a deployment and wait for runs from the UI")
    p.add_argument("--cron", default=None, help="schedule for --serve, e.g. '0 3 * * 1'")
    a = p.parse_args(argv)

    if a.serve:
        training_pipeline.serve(name="emotionvision-pipeline", cron=a.cron,
                                parameters={"config_path": a.config})
        return
    result = training_pipeline(config_path=a.config, train=a.train, candidate_run_id=a.candidate_run_id,
                               candidate_run_name=a.candidate_run_name, promote=a.promote, pull=a.pull,
                               run_dvc=not a.skip_dvc, train_overrides=_parse_overrides(a.train_arg))
    print(json.dumps({k: v for k, v in result.items() if k != "environment"}, indent=2, default=str))


if __name__ == "__main__":
    main()

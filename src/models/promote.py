"""Promote an MLflow run to `champion` in the Model Registry.

Usage:
    python -m src.models.promote --run-name efficientnet_b0_224
    python -m src.models.promote --run-id <run_id>

Then rebuild the deployment artifacts:
    dvc repro -f export
    dvc repro

The functions below are also used by the Prefect pipeline (src/orchestration/flow.py),
which only calls `promote_run` once the candidate passed the promotion criteria.
"""

from __future__ import annotations

import argparse

import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = "emotionvision"
EXPERIMENT_NAME = "emotionvision"
CHAMPION_ALIAS = "champion"


def find_run(client: MlflowClient, run_name: str | None = None, run_id: str | None = None,
             experiment: str = EXPERIMENT_NAME):
    """Latest run with this name in the experiment, or the run with this id."""
    if run_id:
        return client.get_run(run_id)
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        raise SystemExit(f"No MLflow experiment named '{experiment}'")
    runs = client.search_runs([exp.experiment_id], filter_string=f"attributes.run_name = '{run_name}'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if not runs:
        raise SystemExit(f"No run named '{run_name}'")
    return runs[0]


def get_champion(client: MlflowClient, model_name: str = MODEL_NAME):
    """Current champion model version (alias, or `role=champion` tag fallback); None if there is none."""
    try:
        return client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
    except Exception:  # no alias set, or registry without alias support -> tag fallback
        try:
            versions = client.search_model_versions(f"name='{model_name}'")
        except Exception:  # model not registered yet
            return None
        return next((v for v in versions if v.tags.get("role") == CHAMPION_ALIAS), None)


def promote_run(client: MlflowClient, run_id: str, model_name: str = MODEL_NAME) -> str:
    """Register runs:/<run_id>/model and make it the champion. Returns the new version."""
    mv = mlflow.register_model(f"runs:/{run_id}/model", model_name)
    try:
        client.set_registered_model_alias(model_name, CHAMPION_ALIAS, mv.version)
    except Exception:  # registry without alias support -> tag fallback
        for v in client.search_model_versions(f"name='{model_name}'"):
            if v.tags.get("role") == CHAMPION_ALIAS:
                client.delete_model_version_tag(model_name, v.version, "role")
        client.set_model_version_tag(model_name, mv.version, "role", CHAMPION_ALIAS)
    return str(mv.version)


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-name")
    g.add_argument("--run-id")
    args = p.parse_args()

    client = MlflowClient()
    run = find_run(client, run_name=args.run_name, run_id=args.run_id)
    m = run.data.metrics
    print(f"[run] {run.info.run_name} ({run.info.run_id})  val_f1={m.get('best_val_macro_f1', 0):.4f} "
          f"test_acc={m.get('test_accuracy', 0):.4f} test_f1={m.get('test_macro_f1', 0):.4f}")

    version = promote_run(client, run.info.run_id)
    print(f"[ok] {MODEL_NAME} v{version} is now '{CHAMPION_ALIAS}'")


if __name__ == "__main__":
    main()

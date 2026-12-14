"""Prefect pipeline (src/orchestration/flow.py).

The flow runs for real on a temporary Prefect server (prefect_test_harness). External
effects are replaced: commands (dvc, training) by a recorder, the MLflow registry by a fake
client. The pipeline run itself is logged to a throw-away MLflow SQLite store.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("prefect")

from prefect.testing.utilities import prefect_test_harness  # noqa: E402

import src.models.promote as promote_mod  # noqa: E402
from src.orchestration import flow as F  # noqa: E402

ROOT_REPO = Path(__file__).resolve().parents[1]
CHAMPION_FILES = ["models/emotionvision.onnx", "models/champion.pt", "models/model_config.json"]


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    with prefect_test_harness(server_startup_timeout=120):
        yield


# ------------------------------------------------------------------ fakes
def run(run_id, val, f1, acc, name=None):
    return SimpleNamespace(info=SimpleNamespace(run_id=run_id, run_name=name or run_id),
                           data=SimpleNamespace(metrics={"best_val_macro_f1": val, "test_macro_f1": f1,
                                                         "test_accuracy": acc}))


class FakeRegistry:
    """Minimal MlflowClient: runs by id/name, a champion alias, promotion recording."""

    def __init__(self, runs, champion_run_id=None):
        self.runs = {r.info.run_id: r for r in runs}
        self.champion_run_id = champion_run_id

    def get_run(self, run_id):
        return self.runs[run_id]

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id="1")

    def search_runs(self, exp_ids, filter_string, order_by, max_results):
        return [r for r in self.runs.values() if f"'{r.info.run_name}'" in filter_string][:1]

    def get_model_version_by_alias(self, name, alias):
        if not self.champion_run_id:
            raise RuntimeError("no champion")
        return SimpleNamespace(version="1", run_id=self.champion_run_id, tags={})

    def search_model_versions(self, flt):
        return []


@pytest.fixture()
def env(monkeypatch, tmp_path):
    """Recorded commands, fake registry, isolated MLflow store and config."""
    calls: list[list[str]] = []
    state = {"dvc_status": "{}", "fail_on": None, "promoted": []}

    def fake_run_command(cmd, logger=None, tail=30):
        calls.append(cmd)
        if state["fail_on"] and state["fail_on"] in cmd:
            raise F.CommandError(f"{state['fail_on']} failed")
        if cmd[1:3] == ["-m", "dvc"] and cmd[3] == "status":
            return state["dvc_status"]
        if "src.training.train" in cmd:   # simulate train.py --output-dir
            out = F.ROOT / cmd[cmd.index("--output-dir") + 1]
            out.mkdir(parents=True, exist_ok=True)
            (out / "run_summary.json").write_text(json.dumps({"run_id": "trained", "best_val_macro_f1": 0.8}))
        return ""

    registry = FakeRegistry([run("champ", 0.770, 0.767, 0.865), run("good", 0.790, 0.775, 0.870, "kaggle_good"),
                             run("weak", 0.760, 0.700, 0.840), run("trained", 0.800, 0.780, 0.880)],
                            champion_run_id="champ")
    monkeypatch.setattr(F, "run_command", fake_run_command)
    monkeypatch.setattr(F, "mlflow_client", lambda: registry)
    monkeypatch.setattr(promote_mod, "promote_run",
                        lambda client, run_id, model_name="emotionvision": state["promoted"].append(run_id) or "2")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")

    params = yaml.safe_load((ROOT_REPO / "params.yaml").read_text())
    params["pipeline"]["runs_dir"] = "runs/prefect"
    cfg = tmp_path / "params.yaml"
    cfg.write_text(yaml.safe_dump(params))
    monkeypatch.setattr(F, "ROOT", tmp_path)          # candidate outputs land in tmp_path/runs/
    monkeypatch.chdir(tmp_path)                       # MLflow artifacts (./mlruns) stay out of the repo
    return SimpleNamespace(calls=calls, state=state, config=str(cfg), tmp=tmp_path)


def flat(calls):
    return [" ".join(c) for c in calls]


# ------------------------------------------------------------------ flow runs
def test_default_run_only_checks_data(env):
    """Normal run: DVC prepare + status, no training, no MLflow candidate, no promotion."""
    out = F.training_pipeline(config_path=env.config)
    cmds = flat(env.calls)
    assert any("dvc repro prepare" in c for c in cmds) and any("dvc status --json" in c for c in cmds)
    assert not any("src.training.train" in c for c in cmds)
    assert out["candidate"] is None and out["promoted_version"] is None and env.state["promoted"] == []


def test_deployment_stages_are_never_reproduced(env):
    env.state["dvc_status"] = json.dumps({"export": [{"changed deps": {}}], "dvc.yaml:benchmark": []})
    out = F.training_pipeline(config_path=env.config)
    assert out["stale_stages"] == ["benchmark", "export"]
    for c in flat(env.calls):
        assert not any(f"repro {s}" in c for s in ("export", "benchmark", "explain")), c
        assert "repro -f" not in c


def test_qualifying_candidate_dry_run_does_not_promote(env):
    out = F.training_pipeline(config_path=env.config, candidate_run_name="kaggle_good", run_dvc=False)
    assert out["decision"]["promote"] is True
    assert out["promoted_version"] is None and env.state["promoted"] == []   # promote=False by default


def test_qualifying_candidate_is_promoted_when_enabled(env):
    out = F.training_pipeline(config_path=env.config, candidate_run_id="good", promote=True, run_dvc=False)
    assert out["promoted_version"] == "2" and env.state["promoted"] == ["good"]


def test_weak_candidate_is_never_promoted(env):
    out = F.training_pipeline(config_path=env.config, candidate_run_id="weak", promote=True, run_dvc=False)
    assert out["decision"]["promote"] is False and env.state["promoted"] == []
    assert "val_macro_f1_gain" in out["decision"]["summary"]


def test_training_runs_in_isolated_dir_and_is_evaluated(env):
    before = {f: (ROOT_REPO / f).stat().st_mtime_ns for f in CHAMPION_FILES if (ROOT_REPO / f).exists()}
    out = F.training_pipeline(config_path=env.config, train=True, run_dvc=False,
                              train_overrides={"epochs": 1, "max_batches": 2})
    train_cmd = next(c for c in env.calls if "src.training.train" in c)
    out_dir = train_cmd[train_cmd.index("--output-dir") + 1]
    assert out_dir.startswith("runs/prefect/") and "models" not in out_dir
    assert (env.tmp / out_dir / "run_summary.json").exists()
    assert ["--epochs", "1"] == train_cmd[train_cmd.index("--epochs"):train_cmd.index("--epochs") + 2]
    assert "--register" not in train_cmd
    assert out["candidate"]["run_id"] == "trained" and out["decision"]["promote"] is True
    after = {f: (ROOT_REPO / f).stat().st_mtime_ns for f in before}
    assert before == after                      # champion files untouched


def test_pipeline_run_is_logged_to_mlflow(env):
    import mlflow

    out = F.training_pipeline(config_path=env.config, candidate_run_id="good", run_dvc=False)
    logged = mlflow.get_run(out["pipeline_run_id"])
    assert logged.data.tags["decision"].startswith("PROMOTE") and logged.data.tags["promoted"] == "False"
    assert logged.data.metrics["candidate_test_macro_f1"] == pytest.approx(0.775)
    assert logged.data.metrics["champion_test_macro_f1"] == pytest.approx(0.767)
    assert logged.data.params["criteria_min_test_macro_f1"] == "0.7"


def test_failed_dvc_step_fails_the_flow(env):
    env.state["fail_on"] = "repro"
    state = F.training_pipeline(config_path=env.config, return_state=True)
    assert state.is_failed()
    assert not any("src.training.train" in c for c in flat(env.calls))


def test_mlflow_logging_failure_does_not_fail_the_flow(env, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "unsupported-scheme://nowhere")
    state = F.training_pipeline(config_path=env.config, candidate_run_id="weak", run_dvc=False, return_state=True)
    assert state.is_completed()


def test_train_and_existing_candidate_are_exclusive(env):
    state = F.training_pipeline(config_path=env.config, train=True, candidate_run_id="good",
                                run_dvc=False, return_state=True)
    assert state.is_failed()


# ------------------------------------------------------------------ helpers

def test_load_config_reads_params_yaml():
    cfg = F.load_config()
    assert cfg["train"] is False and cfg["promote"] is False     # safe defaults
    assert cfg["criteria"].min_test_macro_f1 == pytest.approx(0.70)
    assert cfg["train_defaults"]["input_size"] == 224


def test_train_command_maps_overrides():
    cmd = F.train_command("r1", "runs/prefect/r1", {"epochs": 2, "max_batches": 5, "pretrained": False})
    assert cmd[:3] == [sys.executable, "-m", "src.training.train"]
    assert cmd[cmd.index("--epochs") + 1] == "2" and cmd[cmd.index("--max-batches") + 1] == "5"
    assert "--no-pretrained" in cmd
    with pytest.raises(ValueError):
        F.train_command("r1", "x", {"output_dir": "models"})
    with pytest.raises(ValueError):
        F.train_command("r1", "x", {"register": True})


def test_parse_overrides():
    assert F._parse_overrides(["epochs=2", "pretrained=false", "model=resnet50"]) == {
        "epochs": 2, "pretrained": False, "model": "resnet50"}
    with pytest.raises(SystemExit):
        F._parse_overrides(["epochs"])


def test_run_command_streams_and_raises():
    log = logging.getLogger("test-flow")
    assert F.run_command([sys.executable, "-c", "print('hello')"], logger=log) == "hello"
    with pytest.raises(F.CommandError, match="boom"):
        F.run_command([sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"], logger=log)


def test_flow_module_not_imported_by_the_api():
    """No retraining at application startup: the serving code never imports the pipeline."""
    for path in (ROOT_REPO / "api").glob("*.py"):
        assert "orchestration" not in path.read_text(encoding="utf-8"), path
    assert "orchestration" not in (ROOT_REPO / "app" / "streamlit_app.py").read_text(encoding="utf-8")

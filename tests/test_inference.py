"""Inference engine helpers (preprocessing, face box)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from api.inference import EmotionEngine, file_md5


def test_square_box_is_clipped_to_image():
    x, y, w, h = EmotionEngine._square_box(x=5, y=5, bw=50, bh=80, w=100, h=100)
    assert x >= 0 and y >= 0
    assert x + w <= 100 and y + h <= 100
    assert w > 0 and h > 0


def test_preprocess_matches_model_input(model_files):
    eng = EmotionEngine(model_files["onnx"], model_files["config"], model_files["detector"])
    face = (np.random.default_rng(0).random((200, 150, 3)) * 255).astype(np.uint8)
    x, display = eng.preprocess(face)
    assert x.shape == (1, 3, 32, 32) and x.dtype == np.float32
    assert display.shape == (32, 32, 3)
    # grayscale replicated on 3 channels (before per-channel normalization)
    unnorm = x[0] * eng.std + eng.mean
    assert np.allclose(unnorm[0], unnorm[1], atol=1e-5) and np.allclose(unnorm[1], unnorm[2], atol=1e-5)


def test_warmup_runs_and_checks_outputs(model_files):
    eng = EmotionEngine(model_files["onnx"], model_files["config"], model_files["detector"])
    eng.warmup()  # dummy model: (1, 7) logits + (1, 7, S, S) cams -> no error


def test_warmup_rejects_wrong_number_of_classes(model_files, tmp_path):
    cfg = json.loads(open(model_files["config"]).read())
    cfg["classes"] = cfg["classes"][:5]          # config says 5 classes, model outputs 7
    bad_cfg = tmp_path / "cfg.json"
    bad_cfg.write_text(json.dumps(cfg))
    eng = EmotionEngine(model_files["onnx"], str(bad_cfg), model_files["detector"])
    with pytest.raises(RuntimeError, match="Unexpected model outputs"):
        eng.warmup()


def test_model_md5_matches_file(model_files):
    eng = EmotionEngine(model_files["onnx"], model_files["config"], model_files["detector"])
    assert eng.model_md5 == hashlib.md5(Path(model_files["onnx"]).read_bytes()).hexdigest()


def test_real_model_md5_matches_dvc_lock():
    """The served ONNX is identified by the same md5 as the DVC `export` output (skipped without the model)."""
    onnx = Path("models/emotionvision.onnx")
    if not onnx.exists():
        pytest.skip("models/emotionvision.onnx not pulled (CI test job)")
    lock = yaml.safe_load(Path("dvc.lock").read_text())
    expected = next(o["md5"] for o in lock["stages"]["export"]["outs"] if o["path"] == "models/emotionvision.onnx")
    assert file_md5(onnx) == expected

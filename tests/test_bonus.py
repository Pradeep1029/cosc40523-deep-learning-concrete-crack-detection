import hashlib
import io
import json

import numpy as np
from PIL import Image
import pytest
import torch

from crack_detection.demo import create_app
from crack_detection.gradcam import gradcam
from crack_detection.inference import load_checkpoint
from crack_detection.models import make_model
from crack_detection.train import main


def fixture_checkpoint(tmp_path, model_name):
    """Synthetic checkpoint for plumbing tests only, never packaged as evidence."""
    d = tmp_path / model_name
    d.mkdir()
    model = make_model(model_name, pretrained=False).eval()
    path = d / f"{model_name}.pt"
    torch.save({"format_version": 1, "model": model_name, "best_epoch": 1,
                "split_sha256": "fixture", "state_dict": model.state_dict()}, path)
    (d / "metrics.json").write_text(json.dumps({
        "status": "complete", "dataset_total_used": 24, "models": [{
            "model": model_name, "best_epoch": 1, "checkpoint": {
                "filename": path.name, "split_sha256": "fixture",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}]}))
    return path, d / "metrics.json"


def png():
    buffer = io.BytesIO()
    Image.new("RGB", (60, 60), (180, 175, 166)).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


@pytest.mark.parametrize(("name", "size"), [("cnn", (32, 32)), ("mobilenet", (7, 7))])
def test_gradcam_frozen_and_unfrozen(name, size):
    model = make_model(name, pretrained=False).eval()
    image = Image.new("RGB", (67, 53), color=(151, 169, 175))
    map_, label, score, native, _ = gradcam(model, name, image)
    assert native == size
    assert map_.shape == (53, 67)
    assert np.isfinite(map_).all() and 0 <= map_.min() <= map_.max() <= 1
    assert label in (0, 1) and .5 <= score <= 1
    assert all(p.grad is None for p in model.parameters())


def test_demo_form_and_json(tmp_path):
    for name in ("cnn", "mobilenet"):
        fixture_checkpoint(tmp_path, name)
    client = create_app(tmp_path).test_client()
    assert b"Concrete Crack Detection" in client.get("/").data
    for name in ("cnn", "mobilenet"):
        result = client.post("/", data={"image": (png(), "patch.png"), "model": name})
        assert result.status_code == 200
        assert b"Model score" in result.data and b"data:image/jpeg;base64," in result.data
        api = client.post("/predict", data={"image": (png(), "patch.png"), "model": name}).json
        assert api["label"] in ("Crack", "No crack")
        assert api["model"] == name and .5 <= api["model_score"] <= 1
    assert client.post("/", data={"image": (io.BytesIO(b"nope"), "nope.jpg")}).status_code == 400
    assert client.post("/", data={"image": (png(), "patch.png"), "model": "missing"}).status_code == 400
    assert client.post("/", data={}).status_code == 400
    too_big = io.BytesIO(b"x" * (9 * 1024 * 1024))
    assert client.post("/predict", data={"image": (too_big, "big.jpg")}).status_code == 413


def test_refuses_corrupt_checkpoint(tmp_path):
    path, record = fixture_checkpoint(tmp_path, "cnn")
    path.write_bytes(b"mismatched bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_checkpoint(path, record)


def test_train_saves_selected_weights(tmp_path):
    data, run = tmp_path / "data", tmp_path / "run"
    for folder, color in [("Negative", 140), ("Positive", 185)]:
        (data / folder).mkdir(parents=True)
        for i in range(15):
            Image.new("RGB", (64, 64), (color, color, color)).save(data / folder / f"{i}.png")
    result = main(["--dataset-root", str(data), "--model", "cnn", "--epochs", "1",
                   "--batch-size", "8", "--save-checkpoints", "--output-dir", str(run)])
    model, _, record = load_checkpoint(run / "cnn.pt", run / "metrics.json")
    assert not model.training and record["best_epoch"] == 1
    assert record["checkpoint"]["split_sha256"] == hashlib.sha256((run / "splits.csv").read_bytes()).hexdigest()
    assert result["models"][0]["checkpoint"] == record["checkpoint"]

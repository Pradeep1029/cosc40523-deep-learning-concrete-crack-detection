"""Load validation-selected checkpoints and apply the training-time evaluation transform."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .models import make_model
from .train import transforms_for

LABELS = ("No crack", "Crack")
MODEL_NAMES = {"cnn": "Small CNN", "mobilenet": "MobileNetV2"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha_stream(stream)


def _sha_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def load_checkpoint(path: Path, run_record: Path):
    """Require the matching metrics record and verify bytes before loading tensors."""
    path, run_record = Path(path), Path(run_record)
    record = json.loads(run_record.read_text())
    matching = [m for m in record["models"]
                if m.get("checkpoint", {}).get("filename") == path.name]
    if len(matching) != 1:
        raise ValueError(f"No unique checkpoint record for {path.name} in {run_record}")
    report = matching[0]
    if record.get("status") != "complete" or report["model"] not in MODEL_NAMES:
        raise ValueError("Expected a completed supported neural-model run")
    if sha256(path) != report["checkpoint"]["sha256"]:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    expected = (1, report["model"], report["best_epoch"], report["checkpoint"]["split_sha256"])
    actual = tuple(payload.get(k) for k in ("format_version", "model", "best_epoch", "split_sha256"))
    if actual != expected:
        raise ValueError("Checkpoint metadata disagrees with the run record")
    model = make_model(report["model"], pretrained=False)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval(), record, report


def model_input(name, image):
    return transforms_for(name, augment=False)[1](image.convert("RGB")).unsqueeze(0)


def prediction(model, name, image):
    with torch.inference_mode():
        scores = model(model_input(name, image)).softmax(1)[0].tolist()
    label = int(scores[1] > scores[0])
    return {"label": LABELS[label], "class_id": label, "model_score": scores[label],
            "crack_score": scores[1], "model": name}

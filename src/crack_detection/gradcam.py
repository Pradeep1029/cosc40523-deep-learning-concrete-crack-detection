"""Predicted-logit Grad-CAM on the checkpoint's own held-out test patches."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .inference import MODEL_NAMES, load_checkpoint, model_input, sha256
from .train import metrics, transforms_for

TARGETS = {"cnn": (8, "features.8 (last convolution)"),
           "mobilenet": (18, "features.18 (last convolution block)")}
OUTCOMES = {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}
ORDER = ("TP", "TN", "FP", "FN")


@torch.enable_grad()
def gradcam(model, name, image):
    """Return a normalized map and prediction without changing trained parameters."""
    activations = []
    target, _ = TARGETS[name]
    hook = model.features[target].register_forward_hook(
        lambda _module, _inputs, output: activations.append(output))
    try:
        # The frozen MobileNet backbone still needs an activation gradient.
        x = model_input(name, image).requires_grad_(True)
        logits = model(x)
        label = int(logits.argmax(1).item())
        a = activations[0]
        grad, = torch.autograd.grad(logits[0, label], a)
        native = (a * grad.mean(dim=(2, 3), keepdim=True)).sum(dim=1, keepdim=True).relu()
        resized = F.interpolate(native, size=(image.height, image.width), mode="bilinear",
                                align_corners=False)[0, 0]
        peak = float(resized.detach().max())
        cam = resized / peak if peak > 0 else resized
        return (cam.detach().numpy(), label, float(logits.softmax(1)[0, label].detach()),
                tuple(native.shape[-2:]), peak)
    finally:
        hook.remove()


def run_gallery(root, run_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"selection": "First path alphabetically in each observed TP, TN, FP and FN category "
                          "of each checkpoint's own test split. No substitute for empty categories.",
            "method": "Grad-CAM on the predicted-class pre-softmax logit. "
                      "Positive spatial evidence normalized per image. Blank if no positive evidence.",
            "dataset": "Concrete Crack Images for Classification, DOI 10.17632/5y9wdsg2zt.1, CC BY 4.0",
            "models": {}}
    fig, axes = plt.subplots(2, 8, figsize=(12.4, 4.0))
    fig.subplots_adjust(left=.074, right=.985, top=.88, bottom=.125, wspace=.08, hspace=.58)
    for row, name in enumerate(MODEL_NAMES):
        run = run_dir / name
        model, record, report = load_checkpoint(run / f"{name}.pt", run / "metrics.json")
        split = run / "splits.csv"
        if sha256(split) != report["checkpoint"]["split_sha256"]:
            raise ValueError(f"Split manifest does not match {name} checkpoint")
        with split.open(newline="") as stream:
            rows = sorted((r for r in csv.DictReader(stream) if r["split"] == "test"),
                          key=lambda r: r["relative_path"])
        paths = [(root / r["relative_path"]).resolve() for r in rows]
        if not all(path.is_relative_to(root.resolve()) for path in paths):
            raise ValueError("Split path escapes the dataset directory")
        y = [int(r["label"]) for r in rows]
        transform = transforms_for(name, augment=False)[1]
        preds = []
        with torch.inference_mode():
            for start in range(0, len(paths), 32):
                batch = []
                for path in paths[start:start+32]:
                    with Image.open(path) as image:
                        batch.append(transform(image.convert("RGB")))
                preds.extend(model(torch.stack(batch)).argmax(1).tolist())
        check = metrics(y, preds)
        if check["confusion_matrix"] != report["test_metrics"]["confusion_matrix"]:
            raise RuntimeError(f"Reloaded {name} predictions do not reproduce its run record")
        errors = {(row["relative_path"], truth, pred)
                  for row, truth, pred in zip(rows, y, preds) if truth != pred}
        with (run / f"{name}_errors.csv").open(newline="") as stream:
            recorded_errors = {(r["relative_path"], int(r["true_label"]), int(r["predicted_label"]))
                               for r in csv.DictReader(stream)}
        if errors != recorded_errors:
            raise RuntimeError(f"Reloaded {name} mistakes do not reproduce its run record")
        observed = [OUTCOMES[pair] for pair in zip(y, preds)]
        summary = {"checkpoint": report["checkpoint"], "target_layer": TARGETS[name][1],
                   "dataset_total_used": record["dataset_total_used"],
                   "test_metrics": check, "examples": []}
        info["models"][name] = summary
        fig.text(.011, .72 - row*.455, MODEL_NAMES[name], size=10, weight="bold", rotation=90,
                 ha="center", va="center")
        for col, outcome in enumerate(ORDER):
            left, right = axes[row, 2*col:2*col+2]
            for ax in (left, right):
                ax.axis("off")
            if outcome not in observed:
                left.set_title(f"{outcome}: none", loc="left", fontsize=9, color="#425566")
                continue
            i = observed.index(outcome)
            with Image.open(paths[i]) as source:
                image = source.convert("RGB")
            cam, pred, score, size, peak = gradcam(model, name, image)
            if pred != preds[i]:
                raise RuntimeError("Batched and single-image labels disagree")
            left.imshow(image)
            right.imshow(image)
            if peak > 0:
                right.imshow(cam, cmap="inferno", vmin=0, vmax=1, alpha=.64*cam**.65)
            left.set_title(f"{outcome}  {paths[i].name}", loc="left", fontsize=8.5)
            display_score = ">99.9%" if .9995 <= score < 1 else f"{score:.1%}"
            right.text(.5, -.08, display_score, transform=right.transAxes, ha="center",
                       va="top", size=8)
            summary["examples"].append({"relative_path": rows[i]["relative_path"],
                                        "outcome": outcome, "true_label": y[i],
                                        "predicted_label": pred, "model_score": score,
                                        "activation_grid": list(size), "positive_map_peak": peak})
    fig.text(.075, .041, "Each pair shows the original patch (left) and its predicted-class overlay (right). "
             "Brighter color means stronger positive evidence within that patch.", fontsize=8.5)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"gradcam_gallery.{ext}", dpi=180, facecolor="white")
    plt.close(fig)
    (out_dir / "gradcam_gallery.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="Parent of cnn/ and mobilenet/")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run_gallery(args.dataset_root, args.run_dir, args.output_dir)


if __name__ == "__main__":
    main()

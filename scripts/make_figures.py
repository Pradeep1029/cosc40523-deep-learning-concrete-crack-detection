"""Make reproducible plots from a completed metrics.json, not imagined values."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(metrics_file: Path, out_dir: Path):
    data = json.loads(metrics_file.read_text(encoding="utf-8"))
    if data.get("status") != "complete" or not data.get("models"):
        raise ValueError("Run experiments first; no complete metrics available")
    out_dir.mkdir(parents=True, exist_ok=True)
    models = data["models"]
    names = [m["model"] for m in models]
    vals = [m["test_metrics"]["f1"] for m in models]
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.bar(names, vals, color="0.40")
    ax.set(ylim=(0, 1.05), ylabel="Held-out test F1", title="Comparison on a shared test set")
    for i, v in enumerate(vals):
        ax.text(i, v + .02, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(out_dir/"test_f1.pdf"); plt.close(fig)
    for m in models:
        cm = np.asarray(m["test_metrics"]["confusion_matrix"], dtype=int)
        fig, ax = plt.subplots(figsize=(3.7, 3.3))
        ax.imshow(cm, cmap="Greys")
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual",
               xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"],
               title=f"{m['model']} test confusion matrix")
        for (i, j), x in np.ndenumerate(cm):
            ax.text(j, i, str(x), ha="center", va="center", color="white" if x > cm.max()/2 else "black")
        fig.tight_layout(); fig.savefig(out_dir/f"{m['model']}_confusion.pdf"); plt.close(fig)
        if m.get("history"):
            h = m["history"]
            fig, ax = plt.subplots(figsize=(5.3, 3.0))
            ax.plot([r["epoch"] for r in h], [r["val_f1"] for r in h], "o-", label="Val. F1")
            ax.plot([r["epoch"] for r in h], [r["val_accuracy"] for r in h], "s--", label="Val. accuracy")
            is_full = data.get("dataset_total_used") == 40000
            epoch_metrics = [row[key] for row in h for key in ("val_f1", "val_accuracy")]
            zoom = is_full and min(epoch_metrics) >= .982
            name = {"cnn": "Small CNN", "mobilenet": "MobileNetV2"}.get(m["model"], m["model"])
            ax.set(xlabel="Epoch", ylabel="Validation metric", xticks=[r["epoch"] for r in h],
                   ylim=(.982, 1.001) if zoom else (0, 1.05), title=name)
            if zoom:
                ax.set_yticks([.985, .990, .995, 1.000])
            ax.grid(axis="y", color=".88", linewidth=.7)
            ax.legend(loc="lower right"); fig.tight_layout()
            fig.savefig(out_dir/f"{m['model']}_learning.pdf"); plt.close(fig)
    if data.get("dataset_total_used") == 40000 and {"cnn", "mobilenet"} <= set(names):
        fig, ax = plt.subplots(figsize=(6.6, 2.5), layout="constrained")
        for name, label, color, marker in (("cnn", "Small CNN", "#543384", "o"),
                                            ("mobilenet", "MobileNetV2", "#126B65", "s")):
            h = next(m["history"] for m in models if m["model"] == name)
            ax.plot([r["epoch"] for r in h], [r["val_f1"] for r in h],
                    marker=marker, markersize=4, color=color, label=label)
        ax.set(xlabel="Epoch", ylabel="Validation F1", xticks=range(1, 6),
               ylim=(.982, 1.001), yticks=[.985, .990, .995, 1.000])
        ax.grid(axis="y", color=".88", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False)
        fig.savefig(out_dir/"full_validation_f1.pdf")
        plt.close(fig)
    table = ["Model & Accuracy & Precision & Recall & F1 & Train s \\\\ ", "\\hline"]
    for m in models:
        x = m["test_metrics"]
        table.append("{} & {:.3f} & {:.3f} & {:.3f} & {:.3f} & {:.1f} \\\\".format(m["model"],
                       x["accuracy"], x["precision"], x["recall"], x["f1"], m["fit_seconds"]))
    (out_dir/"results_table.tex").write_text("\n".join(table)+"\n")
    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("report/figures"))
    a = p.parse_args()
    render(a.metrics, a.output_dir)

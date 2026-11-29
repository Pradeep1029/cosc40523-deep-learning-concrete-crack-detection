"""Send real held-out images through the running demo and record the actual responses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--gallery", type=Path, required=True)
    arg.add_argument("--dataset-root", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("--url", default="http://127.0.0.1:8765")
    a = arg.parse_args()
    gallery = json.loads(a.gallery.read_text())
    page = requests.get(a.url, timeout=30)
    page.raise_for_status()
    assert "Concrete Crack Detection" in page.text
    tests = []
    for model, detail in gallery["models"].items():
        for outcome in ("TP", "TN"):
            example = next(e for e in detail["examples"] if e["outcome"] == outcome)
            path = a.dataset_root / example["relative_path"]
            with path.open("rb") as image:
                reply = requests.post(f"{a.url}/predict", data={"model": model},
                                      files={"image": (path.name, image, "image/jpeg")}, timeout=30)
            reply.raise_for_status()
            result = reply.json()
            assert result["model"] == model and result["class_id"] == example["true_label"]
            assert abs(result["model_score"] - example["model_score"]) < 1e-5
            with path.open("rb") as image:
                form = requests.post(a.url, data={"model": model},
                                     files={"image": (path.name, image, "image/jpeg")}, timeout=30)
            form.raise_for_status()
            assert f"<h2>{result['label']}</h2>" in form.text and "data:image/jpeg;base64," in form.text
            tests.append({"relative_path": example["relative_path"], "truth": example["true_label"],
                          "checkpoint_sha256": detail["checkpoint"]["sha256"],
                          "http_api_status": reply.status_code, "http_form_status": form.status_code,
                          **result})
    bad = requests.post(f"{a.url}/predict", files={"image": ("broken.jpg", b"not a JPEG", "image/jpeg")},
                        timeout=30)
    assert bad.status_code == 400
    record = {"route": "Local HTTP loopback", "valid_uploads": tests,
              "corrupt_upload": {"http_status": bad.status_code, **bad.json()}}
    a.output.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Verified {len(tests)} real image uploads through both the form and JSON endpoint, "
          "plus corrupt-file rejection.")


if __name__ == "__main__":
    main()

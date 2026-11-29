"""Local, browser-based image upload for a trained Vectorise checkpoint."""
from __future__ import annotations

import argparse
import base64
import io
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from .inference import MODEL_NAMES, load_checkpoint, prediction

MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 16_000_000
PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vectorise · Concrete Crack Detection</title>
<style>
* {box-sizing:border-box} body{margin:0;background:#f4f1f7;color:#251a30;
 font:16px/1.55 system-ui,sans-serif} main{max-width:720px;margin:42px auto;
 padding:0 22px 32px} .eyebrow{color:#523185;font-weight:700;font-size:.82rem;
 letter-spacing:.09em;text-transform:uppercase} h1{font-size:clamp(2rem,6vw,2.85rem);
 line-height:1.04;margin:.3em 0} p{margin:.75em 0} form,.result{background:#fff;
 padding:20px 24px;border:1px solid #dbd0e5;border-radius:12px;margin:18px 0}
 label{display:block;font-weight:650;margin-top:10px}
 input,select,button{font:inherit;margin:4px 0 8px;max-width:100%} input{width:100%}
 button{background:#4d2776;color:white;border:0;border-radius:6px;padding:8px 16px;
 font-weight:700;cursor:pointer} .muted{color:#5e526a;font-size:.9rem}
 .error{color:#9b1c27;font-weight:650} .result{display:flex;align-items:center;
 flex-wrap:wrap;gap:18px} .result h2{line-height:1.1;margin:.1rem 0}
 img{width:140px;max-height:150px;object-fit:contain;border-radius:4px}
</style>
</head>
<body><main>
<div class="eyebrow">Vectorise · TCU COSC 50523</div>
<h1>Concrete Crack Detection</h1>
<p>Upload a close-up patch of concrete to see whether the model flags a crack.</p>
<form method="post" enctype="multipart/form-data">
<label for="image">Concrete image</label>
<input id="image" name="image" type="file" accept="image/jpeg,image/png,image/webp" required>
<div class="muted">JPEG, PNG, or WebP, up to 8 MiB and 16 megapixels</div>
<label for="model">Model</label>
<select id="model" name="model">
{% for key, details in choices.items() %}
<option value="{{ key }}" {% if key == selected %}selected{% endif %}>{{ details }}</option>
{% endfor %}
</select>
<div><button type="submit">Classify patch</button></div>
</form>
{% if error %}<p class="error" role="alert">{{ error }}</p>{% endif %}
{% if result %}
<section class="result" aria-live="polite">
<img src="data:image/jpeg;base64,{{ preview }}" alt="Uploaded concrete patch">
<div><h2>{{ result.label }}</h2>
<div>Model score <strong>{{ '%.2f'|format(100 * result.model_score) }}%</strong></div>
<div class="muted">{{ choices[result.model] }} · crack score {{ '%.2f'|format(100 * result.crack_score) }}%</div>
</div></section>
{% endif %}
<p class="muted">The model score is an uncalibrated softmax output, not a measured probability of being right.
The demo does not identify a crack’s location or severity. Uploads are processed in memory.</p>
</main></body></html>
"""


def read_image(data):
    if not data or len(data) > MAX_UPLOAD:
        raise ValueError("Choose an image up to 8 MiB.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in {"JPEG", "PNG", "WEBP"} or im.width * im.height > MAX_PIXELS:
                raise ValueError("Use a JPEG, PNG, or WebP image no larger than 16 megapixels.")
            return ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("Could not read that image. Try another JPEG, PNG, or WebP.") from None


def create_app(run_dir: Path):
    run_dir = Path(run_dir)
    models = {}
    choices = {}
    for name, display in MODEL_NAMES.items():
        directory = run_dir / name
        path, record = directory / f"{name}.pt", directory / "metrics.json"
        if not path.exists() and not record.exists():
            continue
        model, run, report = load_checkpoint(path, record)
        models[name] = model
        choices[name] = (f"{display} · {run['dataset_total_used']:,} patches · "
                         f"epoch {report['best_epoch']}")
    if not models:
        raise FileNotFoundError(f"No checkpoints in {run_dir}. See the README for acquisition or training.")
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD + 64 * 1024

    def page(result=None, preview=None, selected=None, error=None):
        return render_template_string(PAGE, choices=choices, result=result,
                                      preview=preview, error=error, selected=selected)

    def classify():
        selected = request.form.get("model", next(iter(models)))
        if selected not in models:
            raise ValueError("Choose an available model.")
        upload = request.files.get("image")
        if upload is None:
            raise ValueError("Choose a concrete image to upload.")
        image = read_image(upload.stream.read(MAX_UPLOAD + 1))
        return prediction(models[selected], selected, image), image

    @app.errorhandler(413)
    def large(_):
        message = "Choose an image up to 8 MiB."
        if request.path == "/predict":
            return jsonify(error=message), 413
        return page(error=message), 413

    @app.route("/", methods=["GET", "POST"])
    def home():
        if request.method == "GET":
            return page()
        try:
            result, image = classify()
        except ValueError as exc:
            return page(error=str(exc), selected=request.form.get("model")), 400
        image.thumbnail((320, 320))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=86)
        return page(result, base64.b64encode(buf.getvalue()).decode("ascii"), result["model"])

    @app.post("/predict")
    def api():
        try:
            result, _ = classify()
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(result)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/bonus_2k"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    create_app(args.run_dir).run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()

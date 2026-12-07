# Concrete crack detection — COSC 50523

Fall 2026, TCU  
**Jayapradeep Jayaraman Srinivas** · Vectorise · Individual project

I wanted to see how much a convolutional network improves on a simple pixel-based classifier. I trained three models to label small photographs of concrete as crack or no crack.

- Logistic regression on 16×16 grayscale patches, with 256 pixel weights and one intercept.
- A small CNN trained from scratch on 128×128 RGB patches. All 93,954 parameters were trainable.
- MobileNetV2 on 224×224 RGB patches, initialized with TorchVision's ImageNet-1K V1 weights. The feature extractor stayed frozen. Only the final layer trained, accounting for 2,562 of 2,226,434 parameters.

The [IEEE report](report/final_report.pdf) and [submission checklist](SUBMISSION_NOTES.md) are here alongside the source code and recorded experiments. The dataset and weights are not checked into Git. The repository URL has the old course number. This project is for COSC 50523.

## Results

I used all 40,000 patches and one shared split (seed 42). The table reports scores on 6,000 held-out patches, with 3,000 per class.

| Model | Accuracy | Precision | Recall | F1 | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 90.50% | 93.86% | 86.67% | 0.9012 | 170 | 400 |
| Small CNN | 99.73% | 99.80% | 99.67% | 0.9973 | 6 | 10 |
| MobileNetV2 | 99.90% | 99.80% | 100.00% | 0.9990 | 6 | 0 |

All three [original fit jobs](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/actions/runs/42942923951) finished before the report step failed. A [separate run](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/actions/runs/42958596193) built the PDF from the saved fits.

MobileNetV2 missed no cracks on this split and made ten fewer errors than the scratch CNN. The dataset came from 458 source photos, and the available files do not say which crops came from the same photo. Similar crops can therefore cross the splits. These are results for held-out patches, not a test on new buildings.

## Dataset

The dataset is Ç. F. Özgenel's [Concrete Crack Images for Classification](https://doi.org/10.17632/5y9wdsg2zt.1), version 1 (CC BY 4.0). It contains 20,000 cracked and 20,000 intact 227×227 RGB patches.

Mendeley Data hosts the original release. I used a [public Kaggle mirror](https://www.kaggle.com/datasets/arnavr10880/concrete-crack-images-for-classification) and checked the dimensions and class counts of all 40,000 patches. The downloaded archive's SHA-256 is recorded in `results/dataset_provenance.json`.

To download the archive used for the reported results, run this from the repository root.

```bash
python scripts/download_dataset.py --output data --source kaggle
```

Use `--source auto` if you need a fallback mirror. Alternate archives can have different filenames, so check the saved archive hash and split before comparing scores. To use a manual download, arrange the folders like this.

```text
data/
  Positive/  # crack = 1
  Negative/  # no crack = 0
```

`data/` is excluded from Git.

## Set up and run

Use Python 3.11. The recorded full run used Python 3.11.18, PyTorch 2.5.1 on CPU, and torchvision 0.20.1. For an exact Linux CPU setup, use the pinned PyTorch command in the [full-dataset workflow](.github/workflows/full_dataset.yml) before installing the project. Use the appropriate [PyTorch build](https://pytorch.org/get-started/locally/) on other machines. Different versions or hardware can change the fit.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
pytest -q
```

Run each model in a fresh process, as in the original workflow. The merge script checks that the splits match.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
for model in logistic cnn mobilenet; do
  python -m crack_detection.train \
    --dataset-root data --model "$model" --seed 42 \
    --epochs 5 --batch-size 64 --learning-rate 0.001 \
    --workers 2 --verify-images --output-dir "runs/per_model/$model"
done
python scripts/merge_runs.py --run-dir runs/per_model --output-dir runs/final_seed42
```

The recorded CPU runs took about 59 minutes for the CNN and 87 minutes for MobileNetV2. The [full-dataset workflow](.github/workflows/full_dataset.yml) shows the exact environment and commands.

TorchVision downloads the ImageNet-1K V1 weights the first time MobileNetV2 trains. V1 is the weight version. The architecture is MobileNetV2. Leave pretraining enabled to reproduce the transfer-learning result.

Write rerun figures to a separate folder so they do not overwrite the submitted figures.

```bash
python scripts/make_figures.py \
  --metrics runs/final_seed42/metrics.json --output-dir runs/final_seed42/figures
```

The submitted report uses the original records in `results/`. Its learning curves are PNG captures rendered directly from the actual PDFs produced by `scripts/make_figures.py` from those records. The Grad-CAM and error galleries come from the corresponding project scripts. The upload image is a browser screenshot of the running app.

To regenerate the learning curves from the original data, run this from the repository root. The second command needs Poppler.

```bash
python scripts/make_figures.py \
  --metrics results/full40k_seed42_metrics.json --output-dir runs/original_figures
for name in cnn_learning mobilenet_learning full_validation_f1; do
  pdftoppm -r 240 -singlefile -png \
    "runs/original_figures/$name.pdf" "runs/original_figures/$name"
done
```

Rebuild the submitted PDF from the checked-in figures with IEEEtran and LaTeX.

```bash
cd report
pdflatex -interaction=nonstopmode -halt-on-error final_report.tex
pdflatex -interaction=nonstopmode -halt-on-error final_report.tex
bash ../scripts/check_report_pages.sh final_report.pdf
```

## Runnable demo

The local demo accepts a JPEG, PNG, or WebP concrete patch. It shows the selected model, its crack or no-crack prediction, and the softmax score for that label. The score has not been calibrated, and the app does not locate cracks. Uploads stay on your machine.

1. Clone this repository and complete the Python setup above.
2. Download [the demo checkpoint bundle](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/releases/tag/vectorise-demo-v1). It includes both checkpoints, their run records, and two sample patches. Extract it at the repository root to create `runs/bonus_2k/`. The [bundle checksum](results/bonus/checkpoint_bundle.sha256) is available for verification.
3. Start the app and open [http://127.0.0.1:8765](http://127.0.0.1:8765) in your browser.

```bash
unzip /path/to/vectorise-demo-checkpoints.zip -d .
python -m crack_detection.demo --run-dir runs/bonus_2k
```

Choose Small CNN or MobileNetV2 and upload a patch from `runs/bonus_2k/examples/`. The filename gives the true label. You do not need to download the dataset or the ImageNet weights to use the bundle. The app verifies each checkpoint hash before loading it.

### Rebuild the checkpoints and Grad-CAM evidence

The full run did not keep weights. I retrained the two networks for Grad-CAM and the demo on the same 2,000 patches as the flip pilot, with checkpoint saving turned on. These are new fits. Their scores and heatmaps are not results from the full run or from the flip pilot.

I ran the checkpoint fits with Python 3.11.15, PyTorch 2.5.1, torchvision 0.20.1, NumPy 2.4.6, scikit-learn 1.9.1, SciPy 1.17.1, and Pillow 12.3.0 on Apple Silicon CPU. The [run record](results/bonus/README.md) has the rest of the environment details. The exact weights and scores may differ on another machine.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 numpy==2.4.6 \
  scikit-learn==1.9.1 scipy==1.17.1 Pillow==12.3.0
python -m pip install -e '.[test]'
python scripts/download_dataset.py --output data --source kaggle

export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=5
set -o pipefail
for model in cnn mobilenet; do
  out="runs/bonus_2k/$model"
  mkdir -p "$out"
  python -u -m crack_detection.train --dataset-root data --model "$model" \
    --limit-per-class 1000 --seed 42 --epochs 5 --batch-size 64 --learning-rate 0.001 \
    --workers 0 --verify-images --save-checkpoints --output-dir "$out" 2>&1 | tee "$out/training.log"
done
python -m crack_detection.gradcam --dataset-root data --run-dir runs/bonus_2k \
  --output-dir runs/bonus_2k/evidence
```

The training script keeps the epoch with the highest validation F1 and picks the earlier epoch on a tie. Before drawing heatmaps, the Grad-CAM script checks the split hash and replays the test predictions. It uses PyTorch gradients for the predicted-class logit and picks the first file alphabetically in each available outcome (TP, TN, FP, or FN). The heatmaps show which regions supported a prediction. They do not supply a ground-truth crack outline.

With the app running, replay the real-image upload checks using the gallery and dataset from that run.

```bash
python scripts/verify_bonus_demo.py --dataset-root data \
  --gallery runs/bonus_2k/evidence/gradcam_gallery.json \
  --output runs/bonus_2k/evidence/demo_http.json
```

The [bonus evidence](results/bonus/) includes training logs, exact Grad-CAM sample IDs and scores, and the browser and HTTP test records. The report appendix explains what each item supports.

## Saved files

- `report/final_report.pdf` — the IEEE paper (five pages of main content, then references and the bonus appendix).
- `report/final_report.tex` — editable LaTeX source.
- `results/full40k_seed42_metrics.json` — all three models, settings, timing, and test counts.
- `results/full40k_seed42_splits.csv` — the actual image paths used for training, validation, and testing.
- `results/*_errors.csv` — wrong predictions on the 6,000-image test set.
- `results/dataset_provenance.json` — the dataset mirror and archive hash.
- `report/figures/` — plots made from measured data and examples of real errors.

## Flip pilot

To isolate the effect of flips, I trained the same scratch CNN twice on a fixed 2,000-patch sample and changed only the horizontal and vertical flip setting. Both fits used five epochs, the same seed, and the same 300 test patches. Test accuracy and F1 were 98.67% and 0.9868 with flips and 97.00% and 0.9695 without. This is a small pilot, not a second full-dataset result. See the [pilot results](results/ablation_subset_2k_seed42.json) and [commands](.github/workflows/pilot_ablation.yml).

## How the models were compared

The full run used 28,000 patches to train, 6,000 to select the best neural-network epoch, and a separate 6,000 to test. The splits were balanced by class. Logistic regression fitted its scaler on training data only. Both networks used Adam, cross-entropy on two logits, a batch size of 64, and a learning rate of 0.001 for five epochs. Only the training images received random flips. The validation and test sets were not augmented.

## References

- Özgenel, Ç. F. (2018). *Concrete Crack Images for Classification*, Mendeley Data V1. [DOI](https://doi.org/10.17632/5y9wdsg2zt.1)
- Özgenel, Ç. F., and Gönenç Sorguç, A. (2018). *Performance Comparison of Pretrained Convolutional Neural Networks on Crack Detection in Buildings.* [DOI](https://doi.org/10.22260/ISARC2018/0094)
- Zhang, L. et al. (2016). *Road Crack Detection Using Deep Convolutional Neural Network.* [DOI](https://doi.org/10.1109/ICIP.2016.7533052)
- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* [DOI](https://doi.org/10.1109/CVPR.2018.00474)
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations From Deep Networks via Gradient-Based Localization.* [DOI](https://doi.org/10.1109/ICCV.2017.74)

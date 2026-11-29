# Concrete crack detection — COSC 50523

Fall 2026, TCU  
Jayapradeep Jayaraman Srinivas and Harshvardhan Datre (Team Vectorise)

This is our deep learning project. We trained three classifiers to predict whether a photo patch of concrete contains a crack:

- Logistic regression on 16×16 grayscale pixels.
- A small CNN trained from scratch on 128×128 RGB images.
- MobileNetV2, starting from ImageNet weights, with its feature extractor frozen and a new two-class head.

The code, report, and real results are here. The dataset and checkpoint weights are not tracked in Git. The optional demo checkpoints are available separately as release assets.

## Results

We evaluated all three models on the same 6,000 held-out patches from the 40,000-image dataset. The random seed was 42.

| Model | Accuracy | Precision | Recall | F1 | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 90.50% | 93.86% | 86.67% | 0.9012 | 170 | 400 |
| Our CNN | 99.73% | 99.80% | 99.67% | 0.9973 | 6 | 10 |
| MobileNetV2 | 99.90% | 99.80% | 100.00% | 0.9990 | 6 | 0 |

Those are the results from our actual training runs, not numbers taken from another paper. All three [original fit jobs](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/actions/runs/42942923951) passed. The report step in that workflow failed, then a [separate successful run](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/actions/runs/42958596193) rendered the report from the recorded metrics.

**Important limitation:** This dataset was cut from 458 original photos. We had no verified mapping from each patch back to its parent photo, so our random train/validation/test split can put different crops of the same photo into different sets. These scores are for *held-out patches*. They do not tell us how well the models would work on photographs of a new building. We discuss this in the report.

## Dataset

We used Ç. F. Özgenel's [Concrete Crack Images for Classification](https://doi.org/10.17632/5y9wdsg2zt.1), version 1 (CC BY 4.0): 20,000 cracked and 20,000 non-cracked 227×227 RGB images.

The original source is Mendeley Data. For the completed runs we downloaded a [public Kaggle mirror](https://www.kaggle.com/datasets/arnavr10880/concrete-crack-images-for-classification), checked the class counts, and opened all 40,000 files to confirm their dimensions. The downloaded archive's SHA-256 is recorded in `results/dataset_provenance.json`.

To get the same data, run:

```bash
python scripts/download_dataset.py --output data --source auto
```

The downloader tries the Kaggle mirror first and then another public mirror. You can also download the original release yourself and extract it into this structure:

```text
data/
  Positive/  # crack = 1
  Negative/  # no crack = 0
```

`data/` is excluded from Git.

## Set up and run

Use Python 3.11 for the closest match to our experiment. PyTorch 2.5.1 (CPU) and torchvision 0.20.1 were used for the published numbers. Use the appropriate PyTorch installation from [pytorch.org](https://pytorch.org/get-started/locally/) for your own machine; other versions or GPUs can cause small differences.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
pytest -q
```

To match the original workflow, start a fresh process for each full-dataset model:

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

This takes a while on CPU: our CNN took about 59 minutes to fit, and MobileNetV2 about 87 minutes. The [full-dataset workflow](.github/workflows/full_dataset.yml) shows the exact environment and commands.

MobileNetV2 downloads ImageNet-1K V1 weights on its first run. **Do not use `--no-pretrained` when trying to reproduce the transfer-learning result.** That changes the experiment.

After training, create the figures and report from the saved metrics:

```bash
python scripts/make_figures.py \
  --metrics runs/final_seed42/metrics.json --output-dir report/figures
python scripts/export_report_results.py \
  --metrics runs/final_seed42/metrics.json --output report/results_generated.tex
cd report && pdflatex final_report.tex && pdflatex final_report.tex
```

## Runnable demo

Run the demo on your own machine. It accepts a concrete JPEG, PNG, or WebP patch, then shows **Crack** or **No crack**, the selected model, and that prediction's softmax score. The score is uncalibrated, and the app does not locate cracks. Uploads stay on your machine.

1. Clone this repository and complete the Python setup above.
2. Download [the demo checkpoint bundle](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/releases/tag/vectorise-demo-v1). It contains both checkpoints, matched run records, and two sample patches for a quick test. Extract it from the repository root so that the path is `runs/bonus_2k/`. The [bundle checksum](results/bonus/checkpoint_bundle.sha256) is available for verification.
3. Start the app and open [http://127.0.0.1:8765](http://127.0.0.1:8765) in your browser.

```bash
unzip /path/to/vectorise-demo-checkpoints.zip -d .
python -m crack_detection.demo --run-dir runs/bonus_2k
```

Select **Small CNN** or **MobileNetV2** and upload one of the samples from `runs/bonus_2k/examples/`. The sample filenames include their ground-truth label. No dataset download or ImageNet download is needed to run the demo from the bundle. The app checks each weight file's SHA-256 against its run record and refuses mismatched weights.

### Rebuild the checkpoints and Grad-CAM evidence

The original 40,000-patch workflow did not save checkpoints. For the demo and Grad-CAM, we retrained both models separately on the same deterministic 2,000-patch subset used by the flip pilot. The checkpoint fits are **separate experiments**. Their metrics do not replace the full-dataset or flip-pilot tables.

The recorded retrain used Python 3.11.15, PyTorch 2.5.1, torchvision 0.20.1, NumPy 2.4.6, scikit-learn 1.9.1, SciPy 1.17.1, and Pillow 12.3.0 on Apple Silicon CPU. Supplemental package and run settings are in [the run record](results/bonus/README.md). Versions or numerical kernels on other machines can change weights and scores.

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

On first MobileNetV2 training, torchvision downloads the official ImageNet-1K V1 initialization. The saved weights correspond to the best validation F1, with the earlier epoch kept on an exact tie. The Grad-CAM script verifies the split hash and replays the held-out predictions before it makes plots. It shows the first test file alphabetically for each observed outcome (TP, TN, FP, FN), using the model's predicted-class logit. Empty categories stay empty. The overlays are per-image visual clues, not pixel-level annotations.

With the app running, you can replay the real-image upload checks against your gallery and same dataset:

```bash
python scripts/verify_bonus_demo.py --dataset-root data \
  --gallery runs/bonus_2k/evidence/gradcam_gallery.json \
  --output runs/bonus_2k/evidence/demo_http.json
```

The [bonus evidence directory](results/bonus/) contains the new metrics and logs, the original workflow log excerpts, exact Grad-CAM sample IDs and scores, and the browser and HTTP test records. See the report appendix for the three individual bonus claims.

## Saved files

- `report/final_report.pdf` — the IEEE paper (five pages of main content, then references and the bonus appendix).
- `report/final_report.tex` — editable LaTeX source.
- `results/full40k_seed42_metrics.json` — all three models, settings, timing, and test counts.
- `results/full40k_seed42_splits.csv` — the actual image paths used for training, validation, and testing.
- `results/*_errors.csv` — wrong predictions on the 6,000-image test set.
- `results/dataset_provenance.json` — the dataset mirror and archive hash.
- `report/figures/` — plots made from measured data and examples of real errors.

We also compared the same CNN with and without random horizontal/vertical flips on a smaller, fixed 2,000-patch subset (300 held-out test images). With flips, test accuracy was 98.67% and F1 was 0.9868. Without flips, accuracy was 97.00% and F1 was 0.9695. Both runs used five epochs, the same seed, and identical split assignments. This is a small controlled check, **not** a second full-dataset result. The underlying JSON is in `results/ablation_subset_2k_seed42.json`, and the [pilot workflow](.github/workflows/pilot_ablation.yml) shows how we ran it.

## How the models were compared

The full 40,000-image run used 28,000 training patches, 6,000 validation patches, and 6,000 test patches, stratified by label. For the CNN and MobileNetV2, we kept the epoch with the best validation F1 and then tested once. The logistic regression model was fitted on the training set, using training-set statistics only for standardization. Neural-network training used Adam, cross-entropy, batch size 64, learning rate 0.001, and five epochs.

The scripts save metrics and the list of incorrect test predictions. They also save the seed, software versions, and model settings, so the reported numbers can be checked against a rerun. No image or pretrained weights are needed to read the results and paper; you only need them to train again.

## References

- Özgenel, Ç. F. (2018). *Concrete Crack Images for Classification*, Mendeley Data V1. [DOI](https://doi.org/10.17632/5y9wdsg2zt.1)
- Özgenel, Ç. F., and Gönenç Sorguç, A. (2018). *Performance Comparison of Pretrained Convolutional Neural Networks on Crack Detection in Buildings.* [DOI](https://doi.org/10.22260/ISARC2018/0094)
- Zhang, L. et al. (2016). *Road Crack Detection Using Deep Convolutional Neural Network.* [DOI](https://doi.org/10.1109/ICIP.2016.7533052)
- Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* [DOI](https://doi.org/10.1109/CVPR.2018.00474)
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations From Deep Networks via Gradient-Based Localization.* [DOI](https://doi.org/10.1109/ICCV.2017.74)

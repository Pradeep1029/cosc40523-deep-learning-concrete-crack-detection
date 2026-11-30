# Bonus credit evidence

## Experiment tracking

- [Original full-data fit jobs](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/actions/runs/42942923951) all succeeded. The later report job failed. [A separate run](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/actions/runs/42958596193) assembled the results and built the report. The original CNN and MobileNetV2 epoch stdout is excerpted in [full40k_actions_epochs.log](full40k_actions_epochs.log). Full-precision histories, settings, and test metrics are in [the original JSON](../full40k_seed42_metrics.json).
- [Original flip pilot](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/actions/runs/44007398099) completed both fits and uploaded the evidence. Its later Git save failed because a result path was ignored. The [stdout excerpts](pilot_actions_epochs.log), [paired summary](../ablation_subset_2k_seed42.json), and the two full metric files preserve the evidence.

## Retrains for Grad-CAM and demo

These are independent 2,000-patch retrains from November 28, 2026. The original metrics were not overwritten. The downloaded Kaggle archive hash matched [the original dataset record](../dataset_provenance.json), with 20,000 files per class. Both retrains produced the exact same [2,000-patch split manifest](../pilot_seed42_splits.csv) as the earlier pilot (SHA-256 `72824fe36aebc28dc0d8dc28a6d87064c43c76f51548e728e27c2719e22e9a42`). The 1,400 train, 300 validation, and 300 test patches stay distinct by filename, not necessarily by source photo.

Both commands ran in separate processes with `OMP_NUM_THREADS=5`, `OPENBLAS_NUM_THREADS=1`, and `VECLIB_MAXIMUM_THREADS=5`. Python 3.11.15, PyTorch 2.5.1, torchvision 0.20.1, NumPy 2.4.6, scikit-learn 1.9.1, SciPy 1.17.1, Pillow 12.3.0, and Matplotlib 3.11.2 ran on macOS arm64 CPU. The successful MobileNetV2 fit used torchvision ImageNet-1K V1 initialization from `mobilenet_v2-b0353104.pth` (SHA-256 `b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889`), cached before the successful fit. See the [exact commands](../../#rebuild-the-checkpoints-and-grad-cam-evidence) and per-model JSON/log files in this directory. The local dataset root in copied fit records was shortened to `data`.

| Model | Selected epoch | Test accuracy | Test F1 | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small CNN | 5 | 98.33% | 0.9835 | 4 | 1 |
| MobileNetV2 | 1 | 99.00% | 0.9900 | 1 | 2 |

The [Grad-CAM record](gradcam_gallery.json) ties each image, score, and activation grid to the matching checkpoint hash. The gallery script checks the full confusion matrix and error paths on reload. [Gallery figure](../../report/figures/gradcam_gallery.pdf). Original patches by Ç. F. Özgenel, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Overlays are modifications and are not ground-truth annotations.

## Demo

[Setup and demo instructions](../../#runnable-demo) and [checkpoint bundle](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/releases/tag/vectorise-demo-v1). The upload tests exercised both trained models with real held-out positive and negative patches via [local HTTP](demo_http.json) and in [Chrome](demo_browser.json). Both paths rejected a corrupt upload. [Demo screenshot](../../report/figures/demo_browser.png). The [clean-install record](clean_install.txt) covers dependency checks, the downloader, and a fresh extraction of the demo bundle. No synthetic test fixture was used for the demo or Grad-CAM evidence.

No weekly-commit or competition bonus is claimed.

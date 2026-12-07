# Bonus credit evidence

## Experiment tracking

The [original full-data workflow](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/actions/runs/42942923951) finished all three fits before its report job failed. A [separate workflow](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/actions/runs/42958596193) assembled those results and built the PDF. The [epoch log excerpts](full40k_actions_epochs.log) show the original CNN and MobileNetV2 training. The [full-run JSON](../full40k_seed42_metrics.json) has the complete histories, settings, and scores.

The [flip pilot](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/actions/runs/44007398099) finished both fits and uploaded the artifact. The Git save step later failed because a result path was ignored. The [epoch logs](pilot_actions_epochs.log) and [paired results](../ablation_subset_2k_seed42.json) preserve the comparison.

## Retrains for Grad-CAM and demo

The original full run did not save weights. I retrained both networks on November 28, 2026, using the same [2,000-patch split](../pilot_seed42_splits.csv) as the flip pilot and saving checkpoints this time. The split hash was `72824fe36aebc28dc0d8dc28a6d87064c43c76f51548e728e27c2719e22e9a42`. The downloaded archive matched [the original dataset record](../dataset_provenance.json) and contained 20,000 files per class. The 1,400 training, 300 validation, and 300 test patches are separate by filename. Without source-photo IDs, they are not guaranteed to come from different photographs.

The two fits ran separately on macOS arm64 CPU with `OMP_NUM_THREADS=5`, `OPENBLAS_NUM_THREADS=1`, and `VECLIB_MAXIMUM_THREADS=5`. I used Python 3.11.15, PyTorch 2.5.1, torchvision 0.20.1, NumPy 2.4.6, scikit-learn 1.9.1, SciPy 1.17.1, Pillow 12.3.0, and Matplotlib 3.11.2. MobileNetV2 started with torchvision's ImageNet-1K V1 weights, cached before the fit as `mobilenet_v2-b0353104.pth` (SHA-256 `b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889`). See the [training commands](../../#rebuild-the-checkpoints-and-grad-cam-evidence) and this directory's per-model JSON and logs. The local dataset path in the copied fit records is shortened to `data`.

| Model | Selected epoch | Test accuracy | Test F1 | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small CNN | 5 | 98.33% | 0.9835 | 4 | 1 |
| MobileNetV2 | 1 | 99.00% | 0.9900 | 1 | 2 |

On reload, the gallery script verifies the entire test confusion matrix and the exact error paths. The [Grad-CAM record](gradcam_gallery.json) pairs each image and score with its checkpoint hash and activation grid. The [gallery](../../report/figures/gradcam_gallery.png) overlays the model response on original patches by Ç. F. Özgenel, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The overlays are not annotations of the true cracks.

## Demo

Follow the [local setup instructions](../../#runnable-demo) and download the [checkpoint bundle](https://github.com/Pradeep1029/cosc40523-deep-learning-concrete-crack-detection/releases/tag/vectorise-demo-v1). I uploaded real held-out crack and no-crack patches to both checkpoints through [the local HTTP endpoint](demo_http.json) and through [Chrome](demo_browser.json). Both paths rejected a corrupt upload. The [browser screenshot](../../report/figures/demo_browser.png) shows one of the working requests. The [clean-install record](clean_install.txt) covers the dependency check, downloader, and fresh release extraction.

The appendix claims these three bonuses only. It does not claim weekly commits or competition credit.

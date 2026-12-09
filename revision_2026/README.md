# Revision materials

Code and results for the revised analysis of 4× super-resolution in patch-level
histopathology classification with explainable AI (Grad-CAM, LIME and SHAP).
This folder was added for the revision; nothing elsewhere in the repository was changed.

## Pipeline

```
96×96 H&E patch
  → 4× UltraSharp super-resolution → 384×384
  → bilinear resize               → 224×224 (ResNet50, VGG16) or 299×299 (InceptionV3)
  → CNN classifier                → binary tumor prediction
```

The original condition uses the same bilinear resize directly from 96×96. Pixel values
stay in 0–255 and each backbone's `preprocess_input` is applied inside the model.
No stain normalization is applied.

**Dataset:** Kaggle Histopathologic Cancer Detection, 220,025 labeled patches, split at
patch level into 140,816 training, 35,204 validation and 44,005 test patches. A patch is
tumor-positive if its central 32×32 region contains at least one tumor pixel.

**Models:** ResNet50, VGG16 and InceptionV3, each trained once on original patches and
once on 4× UltraSharp-enhanced patches (six models in total), with two-stage fine-tuning
and random seed 42.

## Layout

```
code/
  training/      two-stage fine-tuning for each architecture (fixed hyperparameters, Table 2 of the paper)
  statistics/    paired McNemar tests and paired, class-stratified bootstrap confidence intervals
  fidelity/      super-resolution fidelity, efficiency benchmark and visual comparison
  plots/         training-curve figures
results/
  classification/   metrics with 95% CIs, McNemar tests, per-patch predictions,
                    and runs/ with the config, metrics and confusion matrix of each of the six models
  training_curves/  accuracy and loss curves for all six models, with the raw training logs
  xai/              Grad-CAM, LIME and SHAP tables for all models, effect sizes, faithfulness curves,
                    and per-model folders with per-patch metrics and paired statistics
  fidelity/         per-patch fidelity metrics, filter sweep and the full run log
```

- `code/training/` holds the training script of each architecture (`inception_native_train.py`,
  `resnet50_native_2stage.py`, `vgg16_native_2stage.py`). The 4× UltraSharp models were trained
  with the same scripts, with the image folders set to the enhanced images.
  The exact settings of every run are recorded in `results/classification/runs/*/config_*.json`.
  All six models: Adam, 8 epochs with the backbone frozen (learning rate 1e-3), then 12 epochs
  with the final backbone stage unfrozen (1e-5), ReduceLROnPlateau (factor 0.2, patience 2),
  batch size 32, best validation-loss checkpoint, no early stopping.
- The XAI settings of each model are recorded in `results/xai/<model>/config.json`.
- Paths in the scripts point to `/path/to/project`; set them to your own data location.

## Classification results (test set, n = 44,005)

| Model | Condition | Accuracy | Sensitivity | Specificity | AUC | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| ResNet50 | Original | 0.9617 | 0.9367 | 0.9787 | 0.9909 | 0.0301 |
| ResNet50 | 4× UltraSharp | 0.9457 | 0.9227 | 0.9613 | 0.9858 | 0.0417 |
| VGG16 | Original | 0.9591 | 0.9389 | 0.9728 | 0.9909 | 0.0313 |
| VGG16 | 4× UltraSharp | 0.9520 | 0.9326 | 0.9652 | 0.9876 | 0.0372 |
| InceptionV3 | Original | 0.9548 | 0.9334 | 0.9693 | 0.9885 | 0.0351 |
| InceptionV3 | 4× UltraSharp | 0.9440 | 0.9281 | 0.9549 | 0.9848 | 0.0429 |

95% confidence intervals for every metric and for each difference are in
`results/classification/ALL_bootstrap.csv` (2,000 paired, class-stratified resamples,
percentile method) and `ALL_brier_bootstrap.csv`. McNemar tests (continuity-corrected)
are in `ALL_mcnemar.csv`: χ² = 237.48 (ResNet50), 57.17 (VGG16) and 94.72 (InceptionV3),
all p < 0.001. Per-patch predicted probabilities for both conditions are in
`<model>/<model>_per_patch.csv`.

## XAI evaluation

200 class-balanced test patches per model (100 tumor-positive, 100 tumor-negative), the
same patches for both conditions. Measures: deletion and insertion AUC (5% steps), mean
feature contribution score (top 20% of pixels removed), flip stability (Pearson r), and
ROI-based measures against the central 32×32 region, which is a coarse proxy for tumor
location. Each measure is compared with a random attribution baseline. Conditions are
compared with paired Wilcoxon signed-rank tests with Holm correction.

## Super-resolution fidelity

`code/fidelity/sr_fidelity_3models.py` compares 4× UltraSharp, Real-ESRGAN x4plus and
SwinIR-M x4 with bicubic interpolation on 200 test patches. No higher-resolution ground
truth exists, so each enhanced image is returned to 96×96 and compared with its own
original (round-trip consistency, not biological accuracy).

| Method | PSNR (dB) | SSIM | ΔE2000 |
| --- | --- | --- | --- |
| Bicubic | 36.10 | 0.9930 | 0.94 |
| SwinIR-M x4 | 25.58 | 0.9411 | 3.13 |
| Real-ESRGAN x4 | 25.02 | 0.8885 | 4.47 |
| 4× UltraSharp | 24.23 | 0.8769 | 5.13 |

`results/fidelity/filter_sweep.csv` contains the Gaussian and low-pass filter sweep
(200 patches × 4 methods × 13 filter settings × 2 routes).

## Not included

Model weights (`.h5`), the enhanced image set and the raw dataset are not included
because of their size. The dataset is available from Kaggle; weights and enhanced images
are available from the corresponding author on reasonable request.

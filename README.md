# Enhancing Histological Cancer Cell Detection with XAI and Super-Resolution


**Enhancing Histological Cancer Cell Detection: Integrating XAI with Deep Learning for Improved Accuracy, Interpretability, and Clinical Trust**

The study evaluates three pretrained CNN backbones (**ResNet50, VGG16, and InceptionV3**) on the Kaggle Histopathologic Cancer Detection dataset and compares performance **before and after 4× UltraSharp super-resolution**. Interpretability is analyzed using **Grad-CAM, LIME, and SHAP**, with additional clinical validation and a human trust survey.

## 🧠 Methodology Pipeline
![Pipeline](assets/pipeline.png)

## Highlights

- Patch-level binary histopathology classification on the **Histopathologic Cancer Detection / PCam-derived** dataset
- Comparison of **baseline** vs **4× UltraSharp-enhanced** inputs
- Backbones: **ResNet50, VGG16, InceptionV3**
- Explainability: **Grad-CAM, LIME, SHAP**
- Statistical validation: **bootstrap confidence intervals** and **McNemar's test**
- Human-centered interpretability assessment with **49 participants**

## Key findings reported in the manuscript

- InceptionV3 improved after super-resolution, with accuracy increasing from **0.830** to **0.861**, malignant-class recall increasing from **0.653** to **0.833**, and macro F1 increasing from **0.813** to **0.856**.
- VGG16 showed modest point-estimate gains.
- ResNet50 declined after super-resolution, with accuracy decreasing from **0.949** to **0.918** and macro F1 decreasing from **0.947** to **0.905**.
- Grad-CAM produced the most clinically aligned and trusted explanations among the evaluated XAI methods.

## Repository layout

```text
.
├── README.md
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── docs/
│   ├── github_setup_checklist.md
│   └── repository_plan.md
├── configs/
│   └── README.md
├── scripts/
│   └── README.md
├── notebooks/
│   └── README.md
├── src/
│   └── README.md
├── xai/
│   └── README.md
├── results/
│   └── README.md
└── assets/
    └── README.md
```

## Suggested final project structure after you add your code

```text
.
├── data/
│   ├── raw/
│   ├── processed/
│   ├── sr/
│   └── splits/
├── weights/
│   ├── baseline/
│   └── super_resolution/
├── predictions/
│   ├── baseline/
│   └── super_resolution/
├── figures/
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── explainability/
│   └── utils/
└── scripts/
    ├── 01_prepare_splits.py
    ├── 02_preprocess_baseline.py
    ├── 03_run_ultrasharp_sr.py
    ├── 04_train_resnet50.py
    ├── 05_train_vgg16.py
    ├── 06_train_inceptionv3.py
    ├── 07_evaluate_models.py
    ├── 08_generate_gradcam.py
    ├── 09_generate_lime.py
    ├── 10_generate_shap.py
    └── 11_statistical_analysis.py
```

## Dataset

This work is based on the **Histopathologic Cancer Detection** dataset on Kaggle. The manuscript states that only the **labelled subset (220,025 images)** was used, with a custom train-test split. Patches are **32×32** H&E-stained `.tif` images for binary classification.

> Important: The manuscript also notes that the public patch dataset does **not** expose slide-level or patient-level identifiers, so evaluation should be interpreted as **patch-level generalization**, not guaranteed patient-wise separation.

## Preprocessing pipeline

Two-phase preprocessing was described in the manuscript:

1. **Baseline preprocessing**
   - resize to **224×224**
   - color normalization
   - artifact/background removal
   - normalize pixel values to **[0, 1]**

2. **Super-resolution branch**
   - apply **4× UltraSharp**
   - re-run normalization / compatibility preprocessing
   - use the same downstream CNN evaluation pipeline

## Model configuration reported in the manuscript

## ⚙️ Training Configuration

| Hyperparameter            | Value |
|--------------------------|------|
| Pretrained Weights       | ImageNet |
| Output Activation        | Sigmoid |
| Optimizer                | Adam |
| Initial Learning Rate    | 1 × 10⁻⁴ |
| LR Schedule              | ReduceLROnPlateau (factor = 0.5, patience = 2) |
| Loss Function            | Binary Cross-Entropy |
| Batch Size               | 32 |
| Maximum Epochs           | 20 |
| Train/Validation Split   | 80 / 20 |
| Early Stopping           | Monitor: Validation Accuracy (patience = 3) |
| Data Augmentation        | Horizontal & Vertical Flipping |
| Brightness Adjustment    | δ = 0.1 |
| Contrast Range           | [0.9, 1.1] |

## 🔁 Reproducibility Notes

This repository provides a structured and reproducible implementation of the methodology described in our manuscript:

**"Enhancing Histological Cancer Cell Detection: Integrating XAI with Deep Learning for Improved Accuracy, Interpretability, and Clinical Trust."**

Due to the experiments being conducted on a cloud-based GPU environment, some original artifacts (e.g., trained weights and intermediate prediction arrays) were not preserved.

However, this repository includes a clean and fully reproducible pipeline covering:

- Data preprocessing
- 4× UltraSharp super-resolution workflow
- CNN model training (ResNet50, VGG16, InceptionV3)
- Explainability methods (Grad-CAM, SHAP, LIME)
- Evaluation pipeline

Users can reproduce the results by following the provided scripts and instructions.

---

## 📦 Recommended Files for Full Reproducibility

To strengthen reproducibility, the following files are recommended (and may be added progressively):

## 📦 Model & Dataset Access

Due to GitHub file-size constraints, all large assets are hosted externally on Google Drive.

---

### 📊 Dataset

👉  https://drive.google.com/drive/folders/1tbtC8l-8qu9T-K6VdNnTbIRC-z-nOdx6?usp=sharing
---

### 🔬 Sample Upscaled Dataset by 4× UltraSharp

👉 https://www.kaggle.com/datasets/apurba14/4ultrasharp-enhanced-histopathology-image/data

---

### 🧠 Trained Model(Before applying 4x-ultrasharp)

Download trained CNN models:  
👉  https://drive.google.com/drive/folders/1oSiLuKIvqtw9ryGnWb_ms9BmrOa9BkoP?usp=sharing



---

### 🖼️ Sample Images

Benign samples:  
👉  https://drive.google.com/drive/folders/1pp5GVLy91og7YOt4M3YLg7CE4Mb_jvZi?usp=sharing  

Malignant samples:  
👉  https://drive.google.com/drive/folders/1PHHvkCjdg0Zs0VMQ0IFIkqsVTs2R48VV?usp=sharing
---

### 🧾 Subjective Analysis Survey Outputs

👉 https://drive.google.com/drive/folders/1fBf6duMwk_8gbbDQUYMQfafRlHt02NFR?usp=sharing

### 🧠 Models
- Trained model weights (`.h5` files)

### 📈 Predictions
- `y_true.npy`
- `y_pred.npy`
- `y_prob.npy`

### 🔥 Explainability Outputs
- Grad-CAM visualizations
- SHAP plots
- LIME explanations

### 📊 Evaluation & Statistics
- Confusion matrices
- Metric summaries (accuracy, precision, recall, F1-score)
- Bootstrap confidence interval results
- McNemar test outputs

### 👩‍⚕️ Human Trust Study (if shareable)
- De-identified aggregated survey results
- Summary tables or charts

---

## ⚠️ Note

Due to data privacy, storage constraints, and computational resource limitations, not all artifacts are currently included. However, the repository structure and scripts are designed to allow full regeneration of results.

## Suggested badges

You can add badges at the top of this README after creating the repository:

```md
![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/license-choose%20one-lightgrey)
```

## Citation

If you use this repository, please cite the associated manuscript using the metadata in `CITATION.cff`.

## Contact

For corresponding-author and co-author details, update this section with the final public contact information you want visible on GitHub.

## Repository status

**Starter template prepared from the manuscript.**
Code, trained weights, and figures should be added before making the repository public.

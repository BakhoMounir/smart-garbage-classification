<div align="center">

# ♻️ Smart Garbage Classification
### End-to-End CUDA GPU Deep Learning Pipeline, Optimization Diagnostics & Interactive Deployment
**Elsewedy University of Technology — Polytechnic of Egypt · Neural Networks & Deep Learning Final Project**

[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-97.87%25%20(3--TL%20%2B%20TTA)-0d9488?style=for-the-badge)](results/16_ensemble_confusion_and_per_class.png)
[![Macro AUC](https://img.shields.io/badge/Macro%20AUC-0.9977-6b21a8?style=for-the-badge)](results/13_roc_auc_curves.png)
[![CUDA GPU](https://img.shields.io/badge/CUDA%2012-GTX%201650%20GPU-76b900?style=for-the-badge&logo=nvidia&logoColor=white)](model/modern_models_training_log.json)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22%20%2F%20Keras%203-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](deployment/app.py)

**[📓 Unified Notebook](notebooks/Smart_Garbage_Classification.ipynb) · [📄 Final Technical Report (PDF)](technical_reports/Smart%20Garbage%20Classification%20%E2%80%94%20Final%20Technical%20Report.pdf) · [📊 Presentation (PPTX)](presentation/smart-garbage-classification---elsewedy-university-of-technology.pptx) · [🌐 Streamlit App](deployment/app.py)**

</div>

---

## 📌 Executive Overview

Manual municipal waste sorting is slow, hazardous, expensive, and prone to contamination. This project delivers a complete, reproducible **CUDA GPU deep learning pipeline** that classifies real-world waste photographs into **5 balanced recyclable categories**:

> **`clothes` · `glass` · `metal` · `paper` · `plastic`** *(3,750 balanced RGB images — 750/class, 80/10/10 stratified split)*

Every stage—dataset integrity validation, Exploratory Data Analysis (EDA), image quality assessment, histogram enhancement, real-time augmentation, PCA & t-SNE dimensionality reduction, **4 CUDA-trained neural architectures** (**Custom 4-Block CNN, MobileNetV2, EfficientNetV2B0, ConvNeXtTiny**), a zero-training **3-TL Soft-Voting Ensemble + Horizontal-Flip TTA (`97.87%`)**, Gradient Descent benchmarking (Batch vs. SGD vs. Mini-Batch), bias–variance learning curves, Dropout/Early Stopping ablation, and leakage-free 5-Fold Stratified Cross-Validation—is consolidated in a single executed notebook: [`notebooks/Smart_Garbage_Classification.ipynb`](notebooks/Smart_Garbage_Classification.ipynb).

### 🏆 Headline Achievements (Held-Out Test Set, `n = 375`)

| Metric | Result | Highlights |
|---|:---:|---|
| **Best System (3-TL Soft-Vote Ensemble + Flip TTA)** | **97.87% Acc** | **0.9977 Macro AUC** · Only **8 / 375** errors (`clothes` & `paper` = **100.0%**) |
| **Best Single Architecture (ConvNeXtTiny TL)** | **94.93% Acc** | **0.9970 Macro AUC** · Trained in **2.9 min** on GTX 1650 GPU |
| **Fastest Edge Backbone (MobileNetV2 TL)** | **94.67% Acc** | **0.9962 Macro AUC** · Trained in **1.8 min** · Only 2.62M params |
| **5-Fold Stratified Cross-Validation (`n = 3,375`)** | **91.11% ± 1.06%** | Leakage-free fold-wise `StandardScaler` · **91.08% ± 1.08%** Weighted F1 |
| **PCA Feature Compression (`1,280 → 128`)** | **90.0% Reduction** | Retains **91.47%** validation accuracy vs. 93.33% uncompressed |

<p align="center">
  <img src="results/16_ensemble_confusion_and_per_class.png" alt="3-TL Ensemble + Flip TTA Confusion Matrix and Per-Class Progression" width="96%" />
  <br />
  <em>Figure 1: Best-system 3-TL Soft-Voting Ensemble + Horizontal-Flip TTA (97.87% Test Accuracy, 8 errors / 375) confusion matrix and per-class accuracy gains across all models.</em>
</p>

---

## 📊 Dataset, EDA & Preprocessing

- **Primary Source**: [Kaggle — Garbage Classification (12 Classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) (`15,515` natural web-scraped photographs; links in [`data/dataset_link.txt`](data/dataset_link.txt)).
- **Balancing & Integrity**: Merged `brown-glass`, `green-glass`, and `white-glass` equally (`250` each = `750`), deterministically undersampled (`seed=42`) all 5 classes to **750 images/class (`3,750` total)**, verified **0 corrupted files** via OpenCV, and applied an **80 / 10 / 10 stratified split**:
  - **Train**: `3,000` images (`600/class`) · **Validation**: `375` images (`75/class`) · **Test**: `375` images (`75/class`).
- **Key EDA Finding**: `plastic` exhibits the lowest contrast (`39.08`) and sharpness (`716.32`) while matching `glass` in high mean brightness (`~182`), directly explaining specular glass–plastic confusion.

<table align="center">
  <tr>
    <td align="center" width="56%">
      <img src="results/01_class_distribution.png" alt="Class Distribution across Train, Val, Test" width="100%" />
      <br /><em>Verified 80/10/10 class balance (3,750 images)</em>
    </td>
    <td align="center" width="44%">
      <img src="results/02_sample_images_grid.png" alt="Sample Images per Waste Category" width="100%" />
      <br /><em>Representative 128×128 RGB samples per class</em>
    </td>
  </tr>
</table>

<p align="center">
  <img src="results/03_eda_image_properties.png" alt="EDA Image Quality Properties" width="92%" />
  <br />
  <em>Image quality audit (n = 1,000 stratified sample): brightness, contrast, Laplacian sharpness, and RGB channel distributions.</em>
</p>

<table align="center">
  <tr>
    <td align="center" width="54%">
      <img src="results/04_histogram_enhancement_demo.png" alt="Histogram Enhancement Demo" width="100%" />
      <br /><em>Grayscale histograms &amp; brightness/contrast enhancement</em>
    </td>
    <td align="center" width="46%">
      <img src="results/05_augmented_samples.png" alt="Real-Time Data Augmentation" width="100%" />
      <br /><em>Training-only real-time data augmentation preview</em>
    </td>
  </tr>
</table>

---

## 🧭 Dimensionality Reduction (PCA & t-SNE)

Comparing PCA on downsampled raw pixels (`32×32×3 = 3,072d`) against `1,280`-dim semantic embeddings from frozen ImageNet MobileNetV2 shows that **128 PCA components (90.0% compression)** retain **91.47% validation accuracy** (vs. `93.33%` full). Non-linear **2D t-SNE** (`PCA-50`, `perplexity=30`) cleanly separates `clothes`, `paper`, and `metal`, while exposing the expected `glass`–`plastic` boundary overlap.

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="results/06_pca_explained_variance.png" alt="PCA Explained Variance and Compression Trade-off" width="100%" />
      <br /><em>PCA cumulative variance &amp; compression accuracy trade-off</em>
    </td>
    <td align="center" width="50%">
      <img src="results/07_pca_tsne_2d_projection.png" alt="2D PCA vs 2D t-SNE Projection" width="100%" />
      <br /><em>2D PCA vs. 2D t-SNE class separability (n = 1,000)</em>
    </td>
  </tr>
</table>

---

## 🧠 Model Architectures & Full Held-Out Benchmark (`n = 375`)

All 4 neural architectures were trained end-to-end on an **NVIDIA GeForce GTX 1650 (CUDA 12 / cuDNN 9)** using `ReLU`, `BatchNormalization`, `GlobalAveragePooling2D`, `Dropout (0.4/0.3)`, `Softmax(5)`, Categorical Cross-Entropy, and `Adam` with `EarlyStopping` & `ReduceLROnPlateau`. Transfer-learning models used two-phase training (frozen head → top-layer fine-tuning).

| Model (All CUDA GPU) | Test Acc | Weighted F1 | Macro AUC | Errors (/375) | `clothes` | `glass` | `metal` | `paper` | `plastic` | GPU Train |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **CNN from Scratch** | 82.13% | 81.97% | 0.9782 | 67 | 86.67% | 66.67% | 86.67% | 97.33% | 73.33% | 3.2 min |
| **EfficientNetV2B0 (TL)** | 94.40% | 94.40% | 0.9961 | 21 | 98.67% | 89.33% | 94.67% | 94.67% | 94.67% | 2.0 min |
| **MobileNetV2 (TL)** | 94.67% | 94.62% | 0.9962 | 20 | **100.00%** | 85.33% | **98.67%** | 96.00% | 93.33% | **1.8 min** |
| **ConvNeXtTiny (TL)** | 94.93% | 94.95% | 0.9970 | 19 | 98.67% | 89.33% | 93.33% | 98.67% | 94.67% | 2.9 min |
| **3-TL Soft-Vote Ensemble** | 97.33% | 97.32% | 0.9976 | 10 | **100.00%** | **92.00%** | **98.67%** | 97.33% | **98.67%** | 0 min |
| **3-TL Ensemble + Flip TTA ★** | **97.87%** | **97.85%** | **0.9977** | **8** | **100.00%** | **92.00%** | **98.67%** | **100.00%** | **98.67%** | 0 min |

<table align="center">
  <tr>
    <td align="center" width="52%">
      <img src="results/11b_modern_models_training_curves.png" alt="Two-Phase GPU Training Curves" width="100%" />
      <br /><em>Two-phase GPU training curves (EfficientNetV2B0 &amp; ConvNeXtTiny)</em>
    </td>
    <td align="center" width="48%">
      <img src="results/14_model_comparison.png" alt="4-Model Test Metrics Comparison" width="100%" />
      <br /><em>End-to-end 4-model test benchmark (Acc, Prec, Rec, F1, AUC)</em>
    </td>
  </tr>
</table>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <img src="results/12_confusion_matrices.png" alt="Individual Model Confusion Matrices" width="100%" />
      <br /><em>Individual held-out test confusion matrices</em>
    </td>
    <td align="center" width="50%">
      <img src="results/13_roc_auc_curves.png" alt="Multi-Class OvR ROC AUC Curves" width="100%" />
      <br /><em>One-vs-Rest (OvR) ROC curves &amp; per-class AUC</em>
    </td>
  </tr>
</table>

<p align="center">
  <img src="results/15_error_analysis.png" alt="Misclassified Error Gallery" width="88%" />
  <br />
  <em>Error analysis gallery: 6 of the final 8 ensemble errors stem from transparent glass–plastic specular ambiguity.</em>
</p>

---

## 🔬 Controlled CUDA GPU Diagnostics

### 1. Gradient Descent Variants (Batch vs. Stochastic vs. Mini-Batch)

| Method | Batch Size | Updates / Epoch | Time / Epoch (GPU) | Final Train Loss | Final Val Loss | Best Val Acc |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Batch GD** | 3,000 | 1 | **0.153 s** | 0.4638 | 0.5218 | 84.00% |
| **Stochastic GD (SGD)** | 1 | 600 | 1.182 s | 0.2925 | 0.4968 | 82.13% |
| **Mini-Batch GD (`B = 64`)** | 64 | 47 | 0.255 s | 0.0543 | 0.2624 | 90.67% |
| **Mini-Batch GD (`B = 32`) ★** | 32 | 94 | 0.304 s | **0.0174** | **0.2567** | **91.47%** |

<p align="center">
  <img src="results/08_gd_comparison.png" alt="Gradient Descent Comparison" width="94%" />
</p>

### 2. Bias–Variance Learning Curves (Underfitting vs. Overfitting vs. Appropriate Fitting)

| Regime | Epochs | Train Acc | Val Acc | Train–Val Gap | Final Train Loss | Final Val Loss |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Underfitting (High Bias)** | 25 | 45.57% | 45.07% | 0.50% | 1.5852 | 1.5863 |
| **Overfitting (High Variance)** | 35 | 100.00% | 89.60% | 10.40% | 0.0000 | 0.4724 |
| **Appropriate Fitting (Regularized) ★** | 16 (ES) | 99.90% | **91.73%** | 8.17% | 0.0731 | **0.2549** |

<p align="center">
  <img src="results/09_fitting_regimes_curves.png" alt="Underfitting, Overfitting, and Appropriate Fitting Learning Curves" width="94%" />
</p>

### 3. Regularization Ablation & 5-Fold Stratified Cross-Validation

| Regularization Config | Epochs | Best Val Acc | Test Acc | Gen. Gap | Min Val Loss |
|---|:---:|:---:|:---:|:---:|:---:|
| Baseline (No Regularization) | 35 | 92.80% | 93.60% | 7.73% | 0.2020 |
| Dropout Only (`0.4 / 0.3`) | 35 | **93.60%** | **93.87%** | **6.97%** | 0.2072 |
| Early Stopping Only (`patience = 5`) | 11 | 92.80% | 93.33% | 7.47% | 0.2020 |
| **Full Reg (`BN + Dropout + ES + ReduceLR`) ★** | **16** | 93.33% | 93.60% | 7.67% | **0.1702 (-15.7%)** |

<table align="center">
  <tr>
    <td align="center" width="58%">
      <img src="results/10_regularization_ablation.png" alt="Regularization Ablation Study" width="100%" />
      <br /><em>Regularization ablation: 15.7% lower min val loss in half the epochs</em>
    </td>
    <td align="center" width="42%">
      <img src="results/11_kfold_cv_results.png" alt="5-Fold Stratified Cross-Validation" width="100%" />
      <br /><em>5-Fold Stratified CV: 91.11% ± 1.06% Acc (n = 3,375)</em>
    </td>
  </tr>
</table>

---

## 📂 Repository Structure

```text
smart-garbage-classification/
├── data/
│   └── dataset_link.txt                         # Kaggle & Google Drive dataset sources
├── notebooks/
│   └── Smart_Garbage_Classification.ipynb       # Unified executed notebook (all stages & outputs)
├── model/
│   ├── cnn_scratch_best.keras                   # CUDA GPU 4-Block CNN (82.13%)
│   ├── transfer_model_final.keras               # CUDA GPU MobileNetV2 (94.67%)
│   ├── efficientnetv2b0_best.keras              # CUDA GPU EfficientNetV2B0 (94.40%)
│   ├── *_summary.txt                            # Full Keras layer-by-layer summaries
│   ├── mobilenetv2_embeddings.npz               # Cached 1,280-dim semantic embeddings
│   ├── modern_models_training_log.json          # Two-phase GPU training histories
│   └── README.md                                # Architecture details & ConvNeXtTiny notes
├── results/
│   ├── 01_*.png ... 16_*.png                    # All 17 high-resolution technical figures
│   ├── all_metrics_summary.json                 # Consolidated JSON metrics summary
│   └── *.csv                                    # All 8 experimental CSV tables
├── deployment/
│   └── app.py                                   # Interactive Streamlit app (all 4 models + 97.87% Ensemble)
├── technical_reports/
│   └── Smart Garbage Classification — Final Technical Report.pdf   # 8-page Elsewedy-themed report
├── presentation/
│   ├── smart-garbage-classification---elsewedy-university-of-technology.pptx
│   └── smart-garbage-classification---elsewedy-university-of-technology.pdf
├── requirements.txt
└── README.md
```

> **Note on `convnext_tiny_best.keras`**: The ConvNeXtTiny checkpoint (`219 MB`) exceeds GitHub's `100 MB` single-file limit and is excluded via `.gitignore`; it can be reproduced in **2.9 min** on GPU via the notebook or attached as a GitHub Release asset.

---

## ⚙️ Quick Start

### 1. Clone & Install Dependencies (CUDA 12 GPU)
```bash
git clone https://github.com/BakhoMounir/smart-garbage-classification.git
cd smart-garbage-classification

python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
# On Linux with an NVIDIA GPU:
pip install "tensorflow[and-cuda]"
```

### 2. Run the Unified Notebook
```bash
jupyter notebook notebooks/Smart_Garbage_Classification.ipynb
```
*(By default, `RETRAIN_FULL_MODELS = False` loads saved checkpoints from `model/` while running all EDA, PCA/t-SNE, GD, fitting, regularization, and 5-Fold CV experiments live. Set `RETRAIN_FULL_MODELS = True` in Cell 1 to retrain from scratch.)*

### 3. Launch the Interactive Streamlit Web App
```bash
cd deployment
streamlit run app.py
```
Open `http://localhost:8501` to upload any waste image, switch between the **3-TL Ensemble + Flip TTA (97.87% ★)** and all 4 individual CUDA models, inspect confidence distributions, and view recycling guidance.

---

## 👥 Team Members & Individual Contributions

| Team Member | Individual Contributions |
|---|---|
| **Bakhom Hany** | CUDA 12 GPU pipeline setup, unified notebook integration, MobileNetV2 / EfficientNetV2B0 / ConvNeXtTiny fine-tuning, Soft-Voting Ensemble + TTA, GD comparison, and Streamlit web app. |
| **Wael Salah** | Custom 4-block CNN architecture & hyperparameter tuning, 5-Fold Stratified Cross-Validation, ROC/AUC & Confusion Matrix evaluation, and error analysis. |
| **Salma Ahmed** | Dataset sourcing, integrity validation & 80/10/10 stratified balancing, Exploratory Data Analysis (EDA), image quality assessment, and histogram enhancement. |
| **Malak Mohamed** | Data preprocessing & augmentation pipeline, Dimensionality Reduction (PCA explained variance, compression study, 2D PCA & t-SNE), and technical report drafting. |
| **Nada Gamal** | Underfitting/Overfitting/Appropriate Fitting learning-curve experiments, Regularization ablation (Dropout, BatchNorm, Early Stopping), Elsewedy presentation design, and documentation. |

---

## 📜 License
Developed for academic and educational purposes at **Elsewedy University of Technology — Polytechnic of Egypt**.

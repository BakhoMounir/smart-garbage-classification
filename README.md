# ♻️ Smart Garbage Classification
### Neural Networks & Deep Learning — Final Course Project

---

## 👥 Team Members & Contributions

| Team Member | Key Contributions |
|---|---|
| **Bakhom Hany** | End-to-end CUDA GPU pipeline architecture, unified notebook integration, MobileNetV2 Transfer Learning fine-tuning, Gradient Descent comparison (Batch vs. SGD vs. Mini-Batch), and Streamlit deployment integration. |
| **Wael Salah** | Custom 4-block CNN architecture design & hyperparameter tuning, 5-Fold Stratified Cross-Validation, ROC/AUC & Confusion Matrix evaluation, and error analysis. |
| **Salma Ahmed** | Dataset sourcing, cleaning & 80/10/10 stratified balancing, Exploratory Data Analysis (EDA), image quality assessment (brightness, contrast, Laplacian blur), and histogram enhancement. |
| **Malak Mohamed** | Data preprocessing & augmentation pipeline, Dimensionality Reduction (PCA explained variance, compression study, and 2D PCA/t-SNE visualizations), and technical report drafting. |
| **Nada Gamal** | Underfitting, Overfitting & Appropriate Fitting learning-curve experiments, Regularization ablation study (Dropout, BatchNorm, Early Stopping), presentation design, and documentation. |

---

## 📌 Project Overview

An end-to-end deep learning pipeline for automatically classifying waste images into **5 balanced categories**:
`clothes` · `glass` · `metal` · `paper` · `plastic`

All EDA, image quality analysis, preprocessing, dimensionality reduction, neural network architectures, optimization experiments, regularization ablations, K-fold cross-validation, and evaluation are consolidated into **one reproducible notebook**: [`notebooks/Smart_Garbage_Classification.ipynb`](notebooks/Smart_Garbage_Classification.ipynb).

---

## 📂 Repository Structure

```text
garbage-classification-project/
│
├── data/
│   ├── dataset_link.txt                         ← Dataset sources (Google Drive & Kaggle links)
│   └── filtered_dataset/                        ← Balanced 5-class split (3,750 images: 80/10/10)
│       ├── train/ (600/class = 3,000)
│       ├── val/   ( 75/class =   375)
│       └── test/  ( 75/class =   375)
│
├── notebooks/
│   └── Smart_Garbage_Classification.ipynb       ← Single unified notebook (all stages & outputs)
│
├── model/
│   ├── cnn_scratch_best.keras                   ← CUDA GPU-trained 4-block CNN (82.13%)
│   ├── transfer_model_final.keras               ← CUDA GPU-trained MobileNetV2 (94.67%)
│   ├── efficientnetv2b0_best.keras              ← CUDA GPU-trained EfficientNetV2B0 (94.40%)
│   ├── convnext_tiny_best.keras                 ← CUDA GPU-trained ConvNeXtTiny (94.93% ★)
│   ├── *_summary.txt                            ← Full Keras architecture summaries
│   ├── mobilenetv2_embeddings.npz               ← Cached 1,280-dim embeddings
│   ├── modern_models_training_log.json          ← Two-phase GPU training histories
│   └── README.md                                ← Model details & specifications
│
├── results/
│   ├── 01_class_distribution.png                ← Train / Val / Test class balance
│   ├── 02_sample_images_grid.png                ← Sample images per class
│   ├── 03_eda_image_properties.png              ← Brightness, contrast, blur & RGB distributions
│   ├── 04_histogram_enhancement_demo.png        ← Grayscale histograms & enhancement demo
│   ├── 05_augmented_samples.png                 ← Augmented training samples preview
│   ├── 06_pca_explained_variance.png            ← PCA explained variance & compression study
│   ├── 07_pca_tsne_2d_projection.png            ← 2D PCA & 2D t-SNE class separability plots
│   ├── 08_gd_comparison.png                     ← Batch GD vs. SGD vs. Mini-Batch GD curves
│   ├── 09_fitting_regimes_curves.png            ← Underfitting vs. Overfitting vs. Appropriate Fitting
│   ├── 10_regularization_ablation.png           ← Dropout & Early Stopping ablation study
│   ├── 11_kfold_cv_results.png                  ← 5-Fold Stratified Cross-Validation results
│   ├── 12_confusion_matrices.png                ← Side-by-side confusion matrices (Test Set)
│   ├── 13_roc_auc_curves.png                    ← Multi-class One-vs-Rest ROC/AUC curves
│   ├── 14_model_comparison.png                  ← CNN vs. Transfer Learning visual comparison
│   ├── 15_error_analysis.png                    ← Top misclassified test images
│   ├── all_metrics_summary.json                 ← Consolidated JSON summary of all metrics
│   └── *.csv                                    ← Detailed experimental tables
│
├── deployment/
│   ├── app.py                                   ← Streamlit web application (loads from ../model/)
│   ├── requirements.txt                         ← Deployment dependencies
│   ├── cnn_scratch_best.keras                   ← Local copy for standalone deployment
│   └── drive_link_transfer_model_final.keras.txt
│
├── requirements.txt                             ← Full Python dependencies
└── README.md
```

---

## 📊 Dataset Access & Preparation

- **Primary Source**: [Kaggle — Garbage Classification (12 classes)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)
- **Additional / Pre-Split Source**: [Google Drive Split Folder](https://drive.google.com/drive/folders/1HtsEXOkyO_fN8jbNwUiE0OFhX92oNAyK?usp=sharing) (full links in `data/dataset_link.txt`)
- **Dataset Composition**: 5 balanced classes (`clothes`, `glass` [merged equally from brown/green/white glass], `metal`, `paper`, `plastic`), **750 images per class** (**3,750 images total**).
- **Stratified Split (80 / 10 / 10, `seed=42`)**:
  - **Train**: 3,000 images (600/class)
  - **Validation**: 375 images (75/class)
  - **Test**: 375 images (75/class)

---

## 🧪 Key Experimental Results (Executed on NVIDIA GeForce GTX 1650 — CUDA 12)

### 1. Final 4-Model + Soft-Voting Ensemble Benchmark (Held-Out Test Set, n = 375)

| Model (All CUDA GPU) | Test Acc | Weighted F1 | Macro AUC | Errors (/375) | `clothes` | `glass` | `metal` | `paper` | `plastic` | GPU Train |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **CNN from Scratch** | 82.13% | 81.97% | 0.9782 | 67 | 86.67% | 66.67% | 86.67% | 97.33% | 73.33% | 3.2 min |
| **EfficientNetV2B0 (TL)** | 94.40% | 94.40% | 0.9961 | 21 | 98.67% | 89.33% | 94.67% | 94.67% | 94.67% | 2.0 min |
| **MobileNetV2 (TL)** | 94.67% | 94.62% | 0.9962 | 20 | 100.00% | 85.33% | 98.67% | 96.00% | 93.33% | **1.8 min** |
| **ConvNeXtTiny (TL)** | 94.93% | 94.95% | 0.9970 | 19 | 98.67% | 89.33% | 93.33% | 98.67% | 94.67% | 2.9 min |
| **3-TL Soft-Vote Ensemble** | 97.33% | 97.32% | 0.9976 | 10 | **100.00%** | **92.00%** | **98.67%** | 97.33% | **98.67%** | 0 min |
| **3-TL Ensemble + Flip TTA ★** | **97.87%** | **97.85%** | **0.9977** | **8** | **100.00%** | **92.00%** | **98.67%** | **100.00%** | **98.67%** | 0 min |

### 2. Gradient Descent Comparison (Batch vs. Stochastic vs. Mini-Batch)

| Method | Batch Size | Updates/Epoch | Time / Epoch (GPU) | Final Val Loss | Best Val Acc |
|---|:---:|:---:|:---:|:---:|:---:|
| **Batch GD** | 3,000 | 1 | 0.196 s | 0.5218 | 84.00% |
| **Stochastic GD (SGD)** | 1 | 600 | 1.134 s | 0.4968 | 82.13% |
| **Mini-Batch GD (B=32)** | 32 | 94 | 0.292 s | **0.2567** | **91.47%** |
| **Mini-Batch GD (B=64)** | 64 | 47 | 0.239 s | 0.2624 | 90.67% |

### 3. Underfitting, Overfitting & Appropriate Fitting

| Regime | Epochs Run | Train Acc | Val Acc | Train–Val Gap | Final Val Loss |
|---|:---:|:---:|:---:|:---:|:---:|
| **Underfitting (High Bias)** | 25 | 45.57% | 45.07% | 0.50% | 1.5863 |
| **Overfitting (High Variance)** | 35 | 100.00% | 89.60% | 10.40% | 0.4716 |
| **Appropriate Fitting (Regularized)** | 16 (ES) | 99.90% | **91.73%** | 8.17% | **0.2549** |

### 4. Regularization Ablation (Dropout & Early Stopping)

| Configuration | Epochs Run | Best Val Acc | Test Acc | Gen. Gap | Min Val Loss |
|---|:---:|:---:|:---:|:---:|:---:|
| Baseline (No Regularization) | 35 | 92.80% | 93.60% | 7.73% | 0.2020 |
| Dropout Only (`0.4 / 0.3`) | 35 | **93.60%** | **93.87%** | **6.97%** | 0.2072 |
| Early Stopping Only (`patience=5`) | 11 | 92.80% | 93.33% | 7.47% | 0.2020 |
| Full Reg (`BN + Dropout + ES + ReduceLR`) | 16 | 93.33% | 93.60% | 7.67% | **0.1702** |

### 5. 5-Fold Stratified Cross-Validation (n = 3,375)
- **Mean Accuracy**: **91.11% ± 1.06%**
- **Mean Weighted Precision**: **91.14% ± 1.07%**
- **Mean Weighted Recall**: **91.11% ± 1.06%**
- **Mean Weighted F1-Score**: **91.08% ± 1.08%**

### 6. Dimensionality Reduction (PCA & t-SNE)
- Compressing 1,280-dim MobileNetV2 embeddings down to **128 PCA components (90% compression)** retains **91.20%** validation accuracy (vs. 93.33% uncompressed).
- 2D t-SNE clearly separates `clothes`, `paper`, and `metal`, while revealing slight overlap between transparent `plastic` and `glass` items.

---

## ⚙️ How to Run

### 1. Environment Setup (CUDA GPU)
```bash
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
# On Linux with an NVIDIA GPU, install CUDA/cuDNN wheels for TensorFlow:
pip install "tensorflow[and-cuda]"
```

### 2. Run the Unified Notebook
```bash
jupyter notebook notebooks/Smart_Garbage_Classification.ipynb
```
Or execute non-interactively:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Smart_Garbage_Classification.ipynb
```
*(By default, `RETRAIN_FULL_MODELS = False` loads the saved best checkpoints from `model/` for fast evaluation while executing all EDA, PCA/t-SNE, GD, fitting, regularization, and 5-Fold CV experiments live. Set `RETRAIN_FULL_MODELS = True` in Cell 1 to retrain the full image models from scratch.)*

### 3. Run the Streamlit Web App
```bash
cd deployment
streamlit run app.py
```
Then open `http://localhost:8501` in your browser. The app automatically loads `cnn_scratch_best.keras` and `transfer_model_final.keras` from `../model/`.

---

## 📜 License
This project is developed for academic purposes.

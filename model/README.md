# Model Artifacts & Architecture Details

This folder contains all trained/downloaded models, architecture summaries, and cached feature embeddings for the **Smart Garbage Classification** project.

## Contents

| File | Description | Size |
|---|---|---|
| `cnn_scratch_best.keras` | Best checkpoint of the custom 4-block CNN trained from scratch | ~5.8 MB |
| `cnn_scratch_best_summary.txt` | Full Keras layer-by-layer summary for the custom CNN | ~9 KB |
| `transfer_model_final.keras` | Fine-tuned MobileNetV2 Transfer Learning model (downloaded from Google Drive) | ~26 MB |
| `transfer_model_final_summary.txt` | Full Keras layer-by-layer summary for the MobileNetV2 Transfer Learning model | ~67 KB |
| `efficientnetv2b0_best.keras` | Two-phase GPU fine-tuned EfficientNetV2B0 (94.40% Test Acc, 0.9961 AUC) | ~39 MB |
| `convnext_tiny_best.keras` | Two-phase GPU fine-tuned ConvNeXtTiny (94.93% Test Acc, 0.9970 AUC ★) | ~219 MB |
| `modern_models_training_log.json` | Training/validation epoch histories and timings for EfficientNetV2B0 & ConvNeXtTiny | ~5 KB |
| `mobilenetv2_embeddings.npz` | Cached 1,280-dim MobileNetV2 ImageNet embeddings for all 3,750 dataset images (used by PCA, t-SNE, GD comparison, fitting, regularization, and 5-Fold CV experiments) | ~10 MB |

---

## Model Specifications

### 1. Custom 4-Block CNN from Scratch (`cnn_scratch_best.keras`)
- **Input Shape**: `(128, 128, 3)` RGB, normalized to `[0, 1]` (`img / 255.0`)
- **Convolutional Backbone**: 4 blocks of `Conv2D(32 → 64 → 128 → 256, 3×3, same)` → `BatchNormalization` → `ReLU` → `MaxPooling2D(2×2)`
- **Classifier Head**: `GlobalAveragePooling2D` → `Dense(256)` → `BN` → `ReLU` → `Dropout(0.4)` → `Dense(128)` → `BN` → `ReLU` → `Dropout(0.3)` → `Dense(5, softmax)`
- **Parameters**: `489,477` trainable | `1,728` non-trainable | `491,205` total
- **Optimizer & Loss**: `Adam(lr=5e-4)`, `Categorical Cross-Entropy`
- **Test Performance (375 images, GTX 1650 CUDA GPU)**: Accuracy **82.13%**, Weighted F1 **81.97%**, Macro AUC **0.9782**, Train Time **3.2 min (GPU)**

### 2. Transfer Learning — MobileNetV2 (`transfer_model_final.keras`)
- **Input Shape**: `(128, 128, 3)` RGB, normalized to `[-1, 1]` via `tf.keras.applications.mobilenet_v2.preprocess_input`
- **Backbone**: `MobileNetV2(weights='imagenet', include_top=False)`
- **Custom Head**: `GlobalAveragePooling2D` → `Dense(256)` → `BN` → `ReLU` → `Dropout(0.4)` → `Dense(128)` → `BN` → `ReLU` → `Dropout(0.3)` → `Dense(5, softmax)`
- **Training Strategy**:
  - Phase 1: Frozen backbone, train custom head (`Adam, lr=1e-4`, 10 epochs)
  - Phase 2: Unfreeze last 30 backbone layers, fine-tune (`Adam, lr=1e-5`, 10 epochs)
- **Parameters**: `1,888,645` trainable | `732,352` non-trainable | `2,620,997` total
- **Test Performance (375 images, GTX 1650 CUDA GPU)**: Accuracy **94.67%**, Weighted F1 **94.62%**, Macro AUC **0.9962**, Train Time **1.8 min (GPU)**
- **Original Download Link**: [Google Drive Folder](https://drive.google.com/drive/folders/1p7pRRSoE-NKXgLhp_DJYctrSDRwrSJ9Z?usp=sharing)

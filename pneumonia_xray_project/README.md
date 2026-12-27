# Chest X-ray Pneumonia Detection & 6-Zone Brixia Staging System

A turnkey PyTorch clinical screening and radiographic severity staging pipeline for Chest X-rays using a medical-pretrained **DenseNet-121** (`torchxrayvision`, `densenet121-res224-all`), fine-tuned for recall-prioritized pneumonia detection and 3-class etiology differentiation (`Bacterial`, `Viral`, `Normal`), integrated with **6-Zone Brixia Staging**, **Grad-CAM** explainability, and hospital-hardened upload security.

> **No Training Required:** Pre-trained checkpoints (`fine_tuned_pneumonia.pt` and `fine_tuned_3class_pneumonia.pt`) are included directly under `models/`.

## Quick Start

```powershell
# From repository root (recommended — supports both CXR and Retinal OCT modes)
pip install -r ../requirements.txt
streamlit run src/app.py

# Or from inside pneumonia_xray_project/
pip install -r requirements.txt
streamlit run src/app.py

# Single-scan CLI inference & staging
python src/inference.py path/to/chest_xray.jpg
```

## Overview

- **Backbone:** DenseNet-121 (`densenet121-res224-all`, `6,949,634` params)
- **Framework:** Pure PyTorch + `torchxrayvision`
- **Input Resolution:** `224 × 224` grayscale, scaled to `[-1024, 1024]`
- **Verified Performance (`N = 624` Test Set):**
  - Binary Screening (`fine_tuned_pneumonia.pt`): **99.74% Sensitivity**, 98.33% NPV, **0.9456 ROC-AUC**, 0.9571 PR-AUC
  - 3-Class Etiology (`fine_tuned_3class_pneumonia.pt`): **83.81% Accuracy**, 0.9616 Macro ROC-AUC (**91.28% conditional Bacterial vs. Viral accuracy** across `N = 390` pneumonia scans)
- **Clinical Staging:** 6-Zone Brixia / RALE scoring (`RSS: 0–18`) across `RUZ`, `RMZ`, `RLZ`, `LUZ`, `LMZ`, `LLZ`
- **Security & Audit Export:** 20 MB / 36 MP image validation, low-signal check, EXIF/filename stripping, and JSON/TXT audit downloads

## Project Structure

```text
pneumonia_xray_project/
├── .streamlit/config.toml
├── models/
│   ├── fine_tuned_pneumonia.pt
│   └── fine_tuned_3class_pneumonia.pt
├── src/
│   ├── app.py                 # Unified Streamlit UI (CXR + Retinal OCT router)
│   ├── ui_components.py       # Low-glare PACS CSS & shared UI components
│   ├── security_utils.py      # Upload validation & de-identified audit export
│   ├── staging.py             # 6-Zone anatomical staging & RSS engine
│   ├── gradcam.py             # Grad-CAM saliency heatmap generator
│   ├── utils.py               # Model loading and [-1024, 1024] preprocessing
│   ├── inference.py           # CLI diagnostic + Brixia staging inference
│   ├── evaluate.py            # Binary test evaluation
│   ├── evaluate_3class.py     # 3-class test evaluation
│   ├── train.py               # Optional binary retraining
│   ├── train_3class.py        # Optional 3-class retraining
│   └── reorganize_dataset.py  # Builds 3-class split from filename tags
└── requirements.txt
```

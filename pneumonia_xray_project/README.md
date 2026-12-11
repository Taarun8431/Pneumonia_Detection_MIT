# Chest X-ray Pneumonia Detection & 6-Zone Brixia Staging System

This project implements a PyTorch clinical screening and radiographic severity staging pipeline for Chest X-rays using a medical-pretrained **DenseNet-121** (`torchxrayvision`, `densenet121-res224-all`), fine-tuned for recall-prioritized pneumonia detection and 3-class etiology differentiation (`Bacterial`, `Viral`, `Normal`), integrated with **6-Zone Brixia Staging** and **Grad-CAM** explainability.

## Overview

- **Backbone:** DenseNet-121 (`densenet121-res224-all`, pretrained on CheXpert, NIH ChestX-ray14, MIMIC-CXR, etc.)
- **Framework:** Pure PyTorch + `torchxrayvision` (avoids TensorFlow/Keras serialization conflicts)
- **Input Resolution:** `224 × 224` grayscale, scaled to `[-1024, 1024]`
- **Clinical Staging:** 6-Zone Brixia / RALE scoring (`RSS: 0–18`) across `RUZ`, `RMZ`, `RLZ`, `LUZ`, `LMZ`, `LLZ`
- **Unified Dashboard:** [src/app.py](src/app.py) includes a sidebar modality router linking directly to `../retinal_oct_project/` when available

## Project Structure

```text
pneumonia_xray_project/
├── datasets/                  # Local sample CXRs for smoke testing
├── models/                    # Fine-tuned DenseNet-121 weights (.pt)
│   ├── fine_tuned_pneumonia.pt
│   └── fine_tuned_3class_pneumonia.pt
├── src/
│   ├── app.py                 # Unified Streamlit UI (CXR + Retinal OCT router)
│   ├── inference.py           # CLI diagnostic + Brixia staging inference
│   ├── staging.py             # 6-Zone anatomical staging & RSS engine
│   ├── gradcam.py             # Grad-CAM saliency heatmap generator
│   ├── train.py               # Binary fine-tuning (Normal vs Pneumonia)
│   ├── train_3class.py        # 3-class fine-tuning (Bacterial / Normal / Viral)
│   ├── evaluate.py            # Binary test evaluation
│   ├── evaluate_3class.py     # 3-class test evaluation
│   ├── reorganize_dataset.py  # Builds 3-class split from filename tags
│   └── utils.py               # Model loading and [-1024, 1024] preprocessing
└── requirements.txt
```

## Setup & Usage

```powershell
pip install -r requirements.txt

# Launch Streamlit Web Dashboard
streamlit run src/app.py

# CLI Inference & Staging
python src/inference.py

# Evaluate Models
python src/evaluate.py
python src/evaluate_3class.py
```

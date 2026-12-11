# Chest X-ray Pneumonia Detection & 6-Zone Brixia Staging System

This project implements a PyTorch clinical screening and radiographic severity staging pipeline for Chest X-rays using a medical-pretrained **DenseNet-121** (`torchxrayvision`, `densenet121-res224-all`), fine-tuned for recall-prioritized pneumonia detection and 3-class etiology differentiation (`Bacterial`, `Viral`, `Normal`), integrated with **6-Zone Brixia Staging** and **Grad-CAM** explainability.

## Overview

- **Backbone:** DenseNet-121 (`densenet121-res224-all`, pretrained on CheXpert, NIH ChestX-ray14, MIMIC-CXR, etc.)
- **Framework:** Pure PyTorch + `torchxrayvision` (avoids TensorFlow/Keras serialization conflicts)
- **Input Resolution:** `224 × 224` grayscale, scaled to `[-1024, 1024]`
- **Clinical Staging:** 6-Zone Brixia / RALE scoring (`RSS: 0–18`) across `RUZ`, `RMZ`, `RLZ`, `LUZ`, `LMZ`, `LLZ`
- **Unified Dashboard:** [src/app.py](src/app.py) includes a sidebar modality router linking directly to `../retinal_oct_project/` when available

## Verified Binary Test Performance (`N = 624` Test CXRs)

- **Sensitivity (Recall):** **`99.74%`** (`TP = 389`, `FN = 1`)
- **Negative Predictive Value (NPV):** **`98.33%`**
- **ROC-AUC:** **`0.9456`** | **PR-AUC:** **`0.9571`** | **F2-Score:** **`0.9157`**
- **Inference Speed (GTX 1650):** `21.65 ms` median (`44.3 FPS`)

Full metrics, 8-condition stress tests, and plots are in [FINAL_TESTING_PRESENTATION_REPORT.md](FINAL_TESTING_PRESENTATION_REPORT.md) and `test_reports/`.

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
├── test_reports/              # Confusion matrix, ROC/PR, stress & latency plots
├── industry_standard_tests.py # FDA SaMD / ISO-IEC 25010 / GMLP test suite
├── test_suite.py              # Unit & integration test suite
└── requirements.txt
```

## Setup & Usage

```powershell
pip install -r requirements.txt

# Launch Streamlit Web Dashboard
streamlit run src/app.py

# CLI Inference & Staging
python src/inference.py

# Run Verification & Industry Benchmark Suites
python test_suite.py
python industry_standard_tests.py
```

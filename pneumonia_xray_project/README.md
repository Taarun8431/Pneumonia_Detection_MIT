# Chest X-ray Pneumonia Detection System

This project implements a robust, production-ready pipeline for detecting pneumonia from Chest X-ray images using a pretrained DenseNet model from `torchxrayvision`. It avoids TensorFlow/Keras to ensure compatibility and ease of deployment, relying entirely on PyTorch.

## Overview

- **Model**: DenseNet-121 (densenet121-res224-all)
- **Pretraining**: Trained on large-scale medical datasets (CheXpert, NIH ChestX-ray14, MIMIC-CXR, etc.).
- **Framework**: PyTorch + torchxrayvision
- **Input Resolution**: 224x224
- **Normalization**: [0, 1]

## Why implementation uses `torchxrayvision`?
Standard ImageNet-pretrained models (like those in `torchvision`) are trained on natural images (cats, dogs, cars). Medical images have different statistical properties. `torchxrayvision` provides models specifically trained on **millions of chest X-rays**, ensuring:
1. **Stronger Generalization**: Better features for medical pathologies.
2. **Academic Validity**: Baselines are comparable to SOTA medical imaging research.
3. **Robustness**: Reduced risk of learning spurious correlations compared to training usage smaller/custom datasets.

## Project Structure

```
pneumonia_xray_project/
├── datasets/                 # Sample test images
│   ├── train/
│   │   ├── NORMAL/
│   │   └── PNEUMONIA/
│   └── test/
│       ├── NORMAL/
│       └── PNEUMONIA/
├── models/                   # Fine-tuned model weights (.pt files)
│   ├── fine_tuned_pneumonia.pt
│   └── fine_tuned_3class_pneumonia.pt
├── src/
│   ├── app.py                # Streamlit Web User Interface with Staging Dashboard
│   ├── inference.py          # CLI prediction on test image (with Staging & RSS)
│   ├── staging.py            # 6-Zone Anatomical Staging & Brixia Severity Engine
│   ├── gradcam.py            # Grad-CAM heatmap visualization
│   ├── evaluate.py           # Evaluation script for binary classification
│   ├── evaluate_3class.py    # Evaluation script for 3-class classification
│   ├── train.py              # Fine-tuning script (Binary: Normal vs Pneumonia)
│   ├── train_3class.py       # Fine-tuning script (Bacterial, Viral, Normal)
│   ├── reorganize_dataset.py # Script to organize bacterial vs viral splits
│   └── utils.py              # Model loading and image preprocessing
├── requirements.txt          # Python dependencies
├── PROJECT_REPORT.md         # Comprehensive project technical report
├── System_Design_Document.pdf# Publication-quality system design specification
└── README.md                 # Project documentation
```

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Streamlit Web Application**:
   Launch the interactive browser UI for diagnosis and Grad-CAM visualization:
   ```bash
   streamlit run src/app.py
   ```

3. **CLI Inference**:
   To detect pneumonia on a sample test scan:
   ```bash
   python src/inference.py
   ```

4. **Grad-CAM Visual Explainability**:
   To generate explainable AI attention heatmaps and overlay scans:
   ```bash
   python src/gradcam.py
   ```
   *Generates `gradcam_original.png`, `gradcam_overlay.png`, and `gradcam_result.png`.*

5. **Model Evaluation**:
   Evaluate binary and 3-class models on the complete test dataset:
   ```bash
   python src/evaluate.py
   python src/evaluate_3class.py
   ```

## Constraints & Design Decisions

- **No TensorFlow/Keras**: Eliminates serialization conflicts and dependency hell often associated with TF versions.
- **No Retraining**: Uses frozen weights from broad medical pretraining, arguably superior to fine-tuning on small datasets for general robustness.
- **0 - 1 Normalization**: Images are scaled strictly to [0, 1] as per requirements.

## Expected Performance
- **Accuracy**: Expected ~90-95% AUC on standard benchmarks.
- **Speed**: Optimized inference using PyTorch's `eval()` mode.

# Multi-Modal Clinical AI Platform: Chest X-Ray & Retinal OCT Diagnostics

A modular, pure-PyTorch clinical medical imaging platform combining **Pulmonary Chest X-Ray (CXR) Pneumonia Detection & Brixia Staging** with **Ophthalmic Retinal OCT 8-Class Disease Classification, Post-Hoc Calibration, 4-Tier Clinical Referral Triage & Quantitative Explainable AI (XAI)**.

---

## Key Highlights

### 1. Pulmonary Module (`pneumonia_xray_project/`) — Chest X-Ray
- **Backbone:** `DenseNet-121` (`torchxrayvision`, `densenet121-res224-all`) fine-tuned in PyTorch with recall-prioritized weighted cross-entropy (`[-1024, 1024]` Hounsfield-range grayscale normalization).
- **Binary Screening (`Normal` vs. `Pneumonia`):** **`99.74%` Sensitivity (Recall)**, **`98.33%` NPV**, **`0.9456` ROC-AUC**, and **`0.9571` PR-AUC** on `N = 624` independent test CXRs (`21.65 ms` P50 latency / `44.3 FPS` on GTX 1650).
- **3-Class Etiology Model:** Differentiates `BACTERIAL_PNEUMONIA`, `VIRAL_PNEUMONIA`, and `NORMAL`.
- **6-Zone Brixia Radiographic Severity Staging:** Automatically scores lung zones (`RUZ`, `RMZ`, `RLZ`, `LUZ`, `LMZ`, `LLZ`) from `0–3` via Grad-CAM opacity density (`RSS: 0–18`) and maps patients to 4 care stages (`Normal`, `Mild`, `Moderate`, `Severe ICU`).

### 2. Ophthalmic Module (`retinal_oct_project/`) — Retinal OCT
- **8-Class Pathology Classification:** `AMD`, `CNV`, `CSR`, `DME`, `DR`, `DRUSEN`, `MH`, and `NORMAL`.
- **Forensic Dataset Audit & Deduplication (`Retinal OCT-C8`):** Audited all `24,000` raw scans (`SHA-256`, pixel `MD5`, and 64-bit perceptual `dHash`), removing **`14`** cross-class label-conflicting images (`7` pairs) and **`147`** duplicate copies (`48` cross-split leaks) to yield **`23,839` strictly unique scans** (`train: 18,250`, `val: 2,792`, `test: 2,797`) standardized to `224 × 224` RGB.
- **Proposed Architecture & Training:** Compares `InceptionV3`, `Xception`, and a residual **CBAM-enhanced Xception (`XceptionCBAM`)** trained with `CutMix` ($\alpha=0.3$), `MixUp` ($\alpha=0.2$), label smoothing ($\epsilon=0.05$), and **Clinical Cost-Sensitive Soft-Target Loss**.
- **Post-Hoc Temperature Scaling & Calibrated Ensemble:** Optimizes scalar temperature $T$ on validation NLL and pairs `InceptionV3 + Xception-CBAM` into a calibrated dual-backbone ensemble achieving **`97.50%` test accuracy**, **`0.9749` Macro-F1**, **`0.9989` ROC-AUC**, **`0.0082` ECE**, and **`0 / 350` catastrophic `Urgent → Observation` misses**.
- **4-Tier Clinical Referral Triage & Uncertainty Gate:** Maps predictions to `Urgent` (`CNV`), `Semi-Urgent` (`DME`), `Routine` (`AMD/DR/CSR/MH/DRUSEN`), and `Observation` (`NORMAL`) with De Fauw-inspired penalty scoring and normalized entropy / top-2 margin escalation alerts.
- **Multi-Method Quantitative XAI:** `Grad-CAM`, `Occlusion Sensitivity`, and `LIME` verified with **Deletion / Insertion AUC** faithfulness metrics and 8-condition perturbation stress testing.

---

## Benchmark Summary

### Retinal OCT (`N = 2,797` Leakage-Free Test Set)
| Model / Run | Accuracy (%) [95% CI] | Macro-F1 | ROC-AUC | CNV Recall (%) | ECE (Pre → Post) | Avg Clinical Penalty | P50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_inception_v3` | `97.25` `[96.60, 97.82]` | `0.9724` | `0.9981` | `93.43` | `0.0469 → 0.0081` | `0.206` | `34.64 ms` |
| `baseline_xception` | `97.21` `[96.57, 97.78]` | `0.9721` | `0.9979` | `92.29` | `0.0410 → 0.0097` | `0.226` | `16.64 ms` |
| `proposed_xception_cbam_clinical` | `97.32` `[96.71, 97.85]` | `0.9731` | `0.9983` | `92.57` | `0.0500 → 0.0080` | `0.256` | `17.46 ms` |
| **`proposed_calibrated_ensemble`** | **`97.50`** `[96.89, 98.07]` | **`0.9749`** | **`0.9989`** | **`93.43`** | **`0.0082`** | **`0.192`** | — |

---

## Tech Stack
- **Deep Learning:** PyTorch, `torchvision`, `torchxrayvision`, `timm`
- **Explainable AI:** Custom `GradCAM` / `OCTGradCAM`, `Occlusion Sensitivity`, `LIME`
- **Calibration & Statistics:** `scipy` / L-BFGS Temperature Scaling, `scikit-learn`, Bootstrap 95% CIs, Exact McNemar Test
- **Image Processing & UI:** `OpenCV`, `Pillow`, `scikit-image`, `matplotlib`, `seaborn`, `PyYAML`, `Streamlit`

---

## Repository Structure

```text
├── .gitignore
├── README.md
├── pneumonia_xray_project/
│   ├── src/
│   │   ├── app.py                  # Unified Multi-Modal Streamlit Dashboard (CXR + OCT)
│   │   ├── staging.py              # 6-Zone Brixia Radiographic Severity Engine
│   │   ├── gradcam.py              # CXR Grad-CAM visualization
│   │   ├── train.py, train_3class.py
│   │   ├── evaluate.py, evaluate_3class.py, inference.py
│   │   ├── reorganize_dataset.py, utils.py
│   ├── models/                     # CXR DenseNet-121 weights (.pt)
│   └── requirements.txt
└── retinal_oct_project/
    ├── configs/default.yaml        # Hyperparameters, augmentation & triage matrix
    ├── docs/ARCHITECTURE_SPEC.md   # Technical & experimental design spec
    ├── models/                     # Calibration metadata JSONs (weights excluded from git)
    ├── reports/                    # Audit JSONs, conference tables & benchmark reports
    ├── src/
    │   ├── core/                   # Config loader & deterministic seeding
    │   ├── data/                   # Forensic audit, deduplication, 224px cache & Dataset
    │   ├── models/                 # CBAM attention & backbone factory
    │   ├── training/               # CutMix/MixUp, clinical cost-sensitive loss & trainer
    │   ├── calibration/            # Temperature Scaling & ECE/Brier metrics
    │   ├── triage/                 # 4-tier referral & entropy uncertainty gate
    │   ├── xai/                    # Grad-CAM, Occlusion, LIME & Deletion/Insertion AUC
    │   ├── evaluation/             # Metrics, stress tests, profiler & benchmark suite
    │   └── ui/oct_dashboard.py     # Standalone/embeddable OCT Streamlit UI
    ├── tests/                      # Unit & boundary compliance tests
    └── requirements.txt
```

---

## Setup & Usage

### 1. Install Dependencies
```powershell
pip install -r retinal_oct_project/requirements.txt
pip install -r pneumonia_xray_project/requirements.txt
```

### 2. Launch Unified Clinical Dashboard (Chest X-Ray + Retinal OCT)
```powershell
streamlit run pneumonia_xray_project/src/app.py
```

### 3. Reproduce Retinal OCT Pipeline
```powershell
$env:PYTHONPATH="retinal_oct_project"

# Dataset audit, cleaning & 224x224 cache
python -m src.data.audit_dataset
python -m src.data.clean_and_split
python -m src.data.prepare_224_cache

# Train & calibrate models
python -m src.training.trainer --model inception_v3 --run-name baseline_inception_v3 --aug-mode both --no-cost-sensitive --epochs 10 --patience 4
python -m src.training.trainer --model xception --run-name baseline_xception --aug-mode both --no-cost-sensitive --epochs 6 --patience 4
python -m src.training.trainer --model xception_cbam --run-name proposed_xception_cbam_clinical --aug-mode both --epochs 6 --patience 4

# Evaluate, ensemble & generate summary tables
python -m src.evaluation.benchmark --run-name baseline_inception_v3
python -m src.evaluation.benchmark --run-name baseline_xception --baseline-run baseline_inception_v3
python -m src.evaluation.benchmark --run-name proposed_xception_cbam_clinical --baseline-run baseline_xception
python -m src.evaluation.ensemble_benchmark
python -m src.evaluation.generate_paper_summary

# Run unit & compliance tests
python retinal_oct_project/tests/test_pipeline.py
python retinal_oct_project/tests/test_industry_compliance.py
```

### 4. Run Chest X-Ray Evaluation & Inference
```powershell
cd pneumonia_xray_project
python src/inference.py
python src/evaluate.py
python src/evaluate_3class.py
```
## Repository Structure

| Directory / File | Description |
|------------------|-------------|
| `.streamlit/` | Streamlit application configuration |
| `pneumonia_xray_project/` | Chest X-ray pneumonia detection and severity assessment |
| `retinal_oct_project/` | Retinal OCT disease classification and analysis |
| `.gitignore` | Files and directories excluded from version control |
| `README.md` | Project overview and documentation |

## Quick Navigation

- [Chest X-Ray Module](./pneumonia_xray_project/)
- [Retinal OCT Module](./retinal_oct_project/)
- [Streamlit Configuration](./.streamlit/)

## Clinical Disclaimer
This software is intended strictly for research and clinical decision-support prototyping. It is not an autonomous medical device and must not replace board-certified clinical evaluation.

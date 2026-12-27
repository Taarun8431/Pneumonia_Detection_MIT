# Multi-Modal Clinical AI Platform: Chest X-Ray & Retinal OCT Diagnostics

A turnkey, hospital-hardened, pure-PyTorch medical imaging platform combining **Pulmonary Chest X-Ray (CXR) Pneumonia Detection, 3-Class Etiology & 6-Zone Brixia Staging** with **Ophthalmic Retinal OCT 8-Class Classification, Post-Hoc Temperature Calibration, 4-Tier Clinical Referral Triage & Quantitative Explainable AI (XAI)**.

> **Ready Out-of-the-Box (No Training Required):** All 5 trained PyTorch model checkpoints (`.pt`) and calibration metadata JSONs are bundled directly in the repository under `pneumonia_xray_project/models/` and `retinal_oct_project/models/`. Clone, install `requirements.txt`, and run immediately.

---

## Quick Start (Zero Training Required)

### 1. Clone & Install Dependencies
```powershell
git clone https://github.com/Taarun8431/Pneumonia_Detection_MIT.git
cd Pneumonia_Detection_MIT
pip install -r requirements.txt
```

### 2. Launch Unified Multi-Modal Dashboard (Chest X-Ray + Retinal OCT)
```powershell
streamlit run pneumonia_xray_project/src/app.py
```

Or launch only the standalone Ophthalmic OCT workstation:
```powershell
streamlit run retinal_oct_project/src/ui/oct_dashboard.py
```

### 3. Verify Installation (Optional)
```powershell
python retinal_oct_project/tests/test_pipeline.py
python retinal_oct_project/tests/test_industry_compliance.py
python retinal_oct_project/tests/test_dashboard_deployment.py
```

---

## Included Pre-Trained Checkpoints (Ready for Inference)

| Modality | Checkpoint Path | Architecture / Role | Verified Test Performance |
| :--- | :--- | :--- | :--- |
| **CXR Binary** | `pneumonia_xray_project/models/fine_tuned_pneumonia.pt` | `DenseNet-121` (`Normal` vs. `Pneumonia`) | **99.74% Sensitivity**, 98.33% NPV, **0.9456 ROC-AUC**, `21.65 ms` P50 (`N = 624`) |
| **CXR Etiology** | `pneumonia_xray_project/models/fine_tuned_3class_pneumonia.pt` | `DenseNet-121` (`Bacterial` / `Normal` / `Viral`) | **83.81% Acc**, **0.9616 ROC-AUC**, **91.28% Cond. Bact/Viral Acc** (`N = 624`) |
| **OCT Baseline** | `retinal_oct_project/models/baseline_inception_v3.pt` (+ `_calibration.json`) | `InceptionV3` (`T* = 0.6968`) | **97.25% Acc**, 0.9724 F1, 0.9981 AUC, **0.0081 ECE** (`N = 2,797`) |
| **OCT Baseline** | `retinal_oct_project/models/baseline_xception.pt` (+ `_calibration.json`) | `Xception` (`T* = 0.7282`) | **97.21% Acc**, 0.9721 F1, 0.9979 AUC, **0.0097 ECE** (`N = 2,797`) |
| **OCT Proposed** | `retinal_oct_project/models/proposed_xception_cbam_clinical.pt` (+ `_calibration.json`) | `XceptionCBAM` (`T* = 0.7082`) | **97.32% Acc**, 0.9731 F1, 0.9983 AUC, **0.0080 ECE** (`N = 2,797`) |
| **OCT Ensemble** | Automatic fusion (`baseline_inception_v3` + `proposed_xception_cbam_clinical`) | Calibrated Dual-Backbone Ensemble | **97.50% Acc**, **0.9749 F1**, **0.9989 AUC**, **0.0082 ECE**, **0/350 Urgent Misses** |

---

## Key Capabilities

### 1. Pulmonary Module (`pneumonia_xray_project/`) — Chest X-Ray
- **Recall-Prioritized Screening & Etiology:** Medical-pretrained `DenseNet-121` (`[-1024, 1024]` Hounsfield-range grayscale normalization) for screening (`99.74%` sensitivity) cascaded with 3-class `Bacterial` vs. `Viral` differentiation (`91.28%` conditional pneumonia accuracy).
- **6-Zone Brixia Radiographic Severity Staging:** Automatically scores lung zones (`RUZ`, `RMZ`, `RLZ`, `LUZ`, `LMZ`, `LLZ`) from `0–3` via Grad-CAM opacity density (`RSS: 0–18`) mapped to 4 clinical stages (`Stage 0: Normal` → `Stage 3: Severe ICU`).

### 2. Ophthalmic Module (`retinal_oct_project/`) — Retinal OCT
- **8-Class Pathology Classification:** `AMD`, `CNV`, `CSR`, `DME`, `DR`, `DRUSEN`, `MH`, and `NORMAL`.
- **Forensic Dataset Hygiene (`Retinal OCT-C8`):** Audited `24,000` raw scans (`SHA-256`, pixel `MD5`, 64-bit `dHash`), removing `14` cross-class label collisions and `147` duplicates (`48` cross-split leaks) to yield `23,839` strictly unique scans (`train: 18,250`, `val: 2,792`, `test: 2,797`).
- **Clinical Safety & Multi-Method XAI:** L-BFGS Temperature Scaling calibration, normalized entropy / top-2 margin uncertainty gating, 4-tier De Fauw clinical referral routing, quantitative Deletion/Insertion AUC (`Grad-CAM`, `Occlusion Sensitivity`, `LIME`), and 8-condition perturbation stress testing.

### 3. Hospital-Grade Dashboard Hardening & Security
- Low-glare dark PACS UI with Streamlit CORS & XSRF protection enabled, 20 MB / 36 MP upload validation, low-signal dropout detection, EXIF/filename de-identification via 16-char SHA-256 `scan_id`, `weights_only=True` CXR weight loading, and downloadable TXT/JSON clinical audit reports.

---

## Repository Structure

```text
├── .gitignore
├── .streamlit/config.toml          # Production security & PACS dark theme
├── README.md
├── requirements.txt                # Unified dependencies for CXR + OCT
├── pneumonia_xray_project/
│   ├── .streamlit/config.toml
│   ├── LICENSE
│   ├── README.md
│   ├── requirements.txt
│   ├── models/                     # Included pre-trained CXR weights (.pt)
│   │   ├── fine_tuned_pneumonia.pt
│   │   └── fine_tuned_3class_pneumonia.pt
│   └── src/
│       ├── app.py                  # Unified Multi-Modal Dashboard (CXR + OCT)
│       ├── ui_components.py        # Shared low-glare PACS CSS & UI components
│       ├── security_utils.py       # Upload validation & de-identified CXR audit export
│       ├── staging.py              # 6-Zone Brixia Radiographic Severity Engine
│       ├── gradcam.py              # CXR Grad-CAM visualization
│       ├── utils.py                # Model loading & [-1024, 1024] preprocessing
│       ├── inference.py, evaluate.py, evaluate_3class.py
│       └── train.py, train_3class.py, reorganize_dataset.py
└── retinal_oct_project/
    ├── .streamlit/config.toml
    ├── README.md
    ├── requirements.txt
    ├── configs/default.yaml        # Central hyperparameters & clinical triage matrix
    ├── docs/ARCHITECTURE_SPEC.md   # Technical & experimental specification
    ├── models/                     # Included pre-trained OCT weights (.pt) + calibration JSONs
    │   ├── baseline_inception_v3.pt (+ _calibration.json)
    │   ├── baseline_xception.pt (+ _calibration.json)
    │   └── proposed_xception_cbam_clinical.pt (+ _calibration.json)
    ├── reports/                    # Audit JSONs, benchmark reports & summary tables
    ├── src/
    │   ├── core/                   # Config, seeding, OCT validation & audit export
    │   ├── data/                   # Forensic audit, deduplication, 224px cache & Dataset
    │   ├── models/                 # CBAM attention & backbone factory
    │   ├── training/               # CutMix/MixUp, clinical cost-sensitive loss & trainer
    │   ├── calibration/            # Temperature Scaling & ECE/Brier metrics
    │   ├── triage/                 # 4-tier referral & entropy uncertainty gate
    │   ├── xai/                    # Grad-CAM, Occlusion, LIME & Deletion/Insertion AUC
    │   ├── evaluation/             # Metrics, stress tests, profiler & benchmark suite
    │   └── ui/                     # Standalone/embeddable OCT dashboard & theme adapter
    └── tests/                      # Unit, compliance & deployment AppTest suites
```

---

## Optional: Retraining & Benchmarking from Scratch
Training datasets are excluded from GitHub due to size. If you wish to reproduce dataset cleaning and training from raw cohorts:

```powershell
$env:PYTHONPATH="retinal_oct_project"

# 1. Retinal OCT data audit, cleaning & 224x224 cache
python -m src.data.audit_dataset
python -m src.data.clean_and_split
python -m src.data.prepare_224_cache

# 2. Train & calibrate OCT models
python -m src.training.trainer --model inception_v3 --run-name baseline_inception_v3 --aug-mode both --no-cost-sensitive --epochs 10 --patience 4
python -m src.training.trainer --model xception --run-name baseline_xception --aug-mode both --no-cost-sensitive --epochs 6 --patience 4
python -m src.training.trainer --model xception_cbam --run-name proposed_xception_cbam_clinical --aug-mode both --epochs 6 --patience 4

# 3. Evaluate, ensemble & generate summary tables
python -m src.evaluation.benchmark --run-name baseline_inception_v3
python -m src.evaluation.benchmark --run-name baseline_xception --baseline-run baseline_inception_v3
python -m src.evaluation.benchmark --run-name proposed_xception_cbam_clinical --baseline-run baseline_xception
python -m src.evaluation.ensemble_benchmark
python -m src.evaluation.generate_paper_summary
```

---

## Quick Navigation

- [Chest X-Ray Module](./pneumonia_xray_project/) — Pulmonary pneumonia screening, etiology, and Brixia staging
- [Retinal OCT Module](./retinal_oct_project/) — 8-class ophthalmic OCT triage, calibration, and XAI
- [Streamlit Configuration](./.streamlit/config.toml) — Production security & low-glare dark PACS theme

---

## Clinical Disclaimer
This software is intended strictly for research and clinical decision-support prototyping. It is not an autonomous medical device and must not replace board-certified clinical evaluation.

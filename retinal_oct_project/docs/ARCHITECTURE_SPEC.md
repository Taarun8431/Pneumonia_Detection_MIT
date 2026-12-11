# RetinalVision-Calibrated: System Architecture & Conference Publication Specification

## 1. Executive Summary & Research Positioning

This project implements a clinically calibrated, uncertainty-aware **8-Class Retinal OCT Disease Classification, Triage, and Quantitative Explainability Platform** inside `retinal_oct_project/`, designed to coexist cleanly alongside the existing Chest X-Ray Pneumonia system (`pneumonia_xray_project/`).

Rather than merely replicating Noor et al. (*RetinaVision*, IEEE WIECON-ECE 2025), this architecture explicitly addresses **four critical scientific and clinical gaps** identified across Noor et al. (2025) and De Fauw et al. (*Nature Medicine*, 2018):

| Gap in Prior Literature (*RetinaVision*, 2025) | Clinical / Scientific Risk | Our Novel Contribution |
| :--- | :--- | :--- |
| **1. No Patient-Level / Duplicate Leakage Audit** | Public OCT datasets often share patient scans or duplicates across `train`/`val`/`test`, artificially inflating accuracy. | **Forensic Data Hygiene Pipeline**: SHA-256 exact-duplicate removal + filename patient-ID leakage detection + patient-disjoint stratified splitting. |
| **2. Unweighted Loss & No Clinical Risk Triage** | Plain `categorical_crossentropy` penalizes missing sight-threatening **CNV** equally to confusing **DRUSEN** vs. **NORMAL**. | **Clinical Cost-Sensitive Loss + 4-Tier Triage (adapted from De Fauw et al.)**: Urgency-weighted training + mapping to `Urgent`, `Semi-Urgent`, `Routine`, `Observation Only` + Clinical Penalty Score. |
| **3. Uncalibrated Overconfident Probabilities** | Standard CNN softmax outputs are poorly calibrated and offer no uncertainty warning on borderline/noisy scans. | **Post-Hoc Temperature Scaling + Uncertainty Gate**: Validation-optimized Temperature $T$, Expected Calibration Error (ECE), Brier Score, and predictive entropy flagging. |
| **4. Qualitative-Only XAI & No Stress Testing** | Visual heatmaps alone do not prove causal lesion localization or robustness to scanner noise / low-res telemedicine. | **Quantitative XAI Faithfulness & ISO/FDA Stress Suite**: Insertion/Deletion AUC for Grad-CAM + Occlusion Sensitivity + LIME, plus Gaussian noise, exposure, tilt, and `112×112` downsampling stress tests. |

---

## 2. Software Engineering Architecture (Separation of Concerns)

The codebase follows strict **modular Separation of Concerns (SoC)**, **Dependency Inversion** (configuration-driven components), and **Single Responsibility** boundaries:

```text
retinal_oct_project/
├── configs/
│   └── default.yaml              # Single source of truth for paths, seeds, hyperparameters, triage matrix
├── docs/
│   └── ARCHITECTURE_SPEC.md      # This formal engineering & publication specification
├── models/                       # Versioned checkpoints (.pt) + calibration temperature metadata (.json)
├── reports/                      # Audit JSONs, ablation tables, ROC/PR/Calibration/XAI figures
├── src/
│   ├── core/
│   │   ├── config.py             # Typed dataclass configuration loader & validator
│   │   └── reproducibility.py    # Deterministic seeding (PyTorch, NumPy, Python, cuDNN) & device manager
│   ├── data/
│   │   ├── audit_dataset.py      # SHA-256 duplicate audit, patient-ID leakage detector, image integrity check
│   │   ├── clean_and_split.py    # Deduplication & patient-disjoint train/val/test builder
│   │   └── dataset.py            # PyTorch Dataset/DataLoader + anatomically valid OCT transforms
│   ├── models/
│   │   ├── attention.py          # Lightweight CBAM (Channel + Spatial Attention) block
│   │   └── factory.py            # Pretrained model factory (InceptionV3, Xception, Xception-CBAM, ConvNeXt-Tiny)
│   ├── training/
│   │   ├── augmentations.py      # CutMix (alpha=0.3) & MixUp (alpha=0.2) batch regularizers
│   │   ├── losses.py             # Soft-target Cross-Entropy + Clinical Cost-Sensitive Focal/Weighted Loss
│   │   └── trainer.py            # AMP-enabled training loop, gradient accumulation, early stopping, logging
│   ├── calibration/
│   │   └── temperature_scaling.py# L-BFGS / Adam NLL Temperature Scaling + ECE, MCE, Brier & Reliability plot
│   ├── triage/
│   │   └── clinical_triage.py    # 4-Tier Referral Engine + De Fauw-inspired Penalty Matrix + Entropy Gate
│   ├── xai/
│   │   ├── gradcam.py            # Architecture-agnostic Grad-CAM
│   │   ├── occlusion.py          # Sliding-window Occlusion Sensitivity
│   │   ├── lime_explainer.py     # Superpixel LIME explanation
│   │   └── faithfulness.py       # Quantitative Insertion / Deletion AUC evaluator
│   ├── evaluation/
│   │   ├── metrics.py            # Macro/per-class metrics, 95% Bootstrap CIs, McNemar's test
│   │   ├── stress_test.py        # Environmental perturbation robustness suite
│   │   └── profiler.py           # P50/P95/P99 latency, FPS, parameter count, peak GPU VRAM
│   └── ui/
│       └── oct_dashboard.py      # Standalone Streamlit view (also importable into unified app)
└── tests/
    └── test_pipeline.py          # Unit & integration tests (shapes, determinism, triage rules, boundary safety)
```

---

## 3. Target Disease Taxonomy & Clinical Referral Mapping

### 3.1 8-Class Retinal OCT Classification (`Retinal OCT-C8`)
1. **CNV** (*Choroidal Neovascularization*) — Subretinal neovascular membranes / fibrovascular PED; rapid irreversible vision loss risk.
2. **DME** (*Diabetic Macular Edema*) — Intraretinal cystoid fluid spaces & macular thickening.
3. **AMD** (*Age-Related Macular Degeneration*) — RPE degeneration, geographic atrophy, subretinal fluid/deposits.
4. **DR** (*Diabetic Retinopathy*) — Diabetic retinal layer disorganization and exudative changes.
5. **CSR** (*Central Serous Retinopathy*) — Subretinal fluid accumulation with neurosensory retinal detachment.
6. **MH** (*Macular Hole*) — Partial- or full-thickness foveal retinal defect.
7. **DRUSEN** (*Drusen*) — Sub-RPE deposits in Bruch's membrane (early dry AMD marker).
8. **NORMAL** (*Normal Retina*) — Intact macular contour and retinal layers.

### 3.2 4-Tier Clinical Referral Mapping (Adapted from De Fauw et al., 2018)
- **Urgent Referral (`Tier 3`)**: `CNV` — requires immediate anti-VEGF / specialist assessment.
- **Semi-Urgent Referral (`Tier 2`)**: `DME` — referable macular edema requiring prompt intervention.
- **Routine Referral (`Tier 1`)**: `AMD`, `DR`, `CSR`, `MH`, `DRUSEN` — scheduled ophthalmology follow-up.
- **Observation Only (`Tier 0`)**: `NORMAL` — routine screening / no acute intervention.

### 3.3 Clinical Misclassification Penalty Matrix (Inspired by De Fauw et al. Suppl. Fig. 6a)
Underdiagnosis of sight-threatening pathologies carries exponentially higher clinical cost than conservative overdiagnosis:

| True \ Predicted | Urgent | Semi-Urgent | Routine | Observation |
| :--- | :---: | :---: | :---: | :---: |
| **Urgent (`CNV`)** | `0` | `4` | `16` | `100` |
| **Semi-Urgent (`DME`)** | `1` | `0` | `4` | `16` |
| **Routine (`AMD/DR/CSR/MH/DRUSEN`)** | `2` | `1` | `0` | `4` |
| **Observation (`NORMAL`)** | `3` | `2` | `1` | `0` |

---

## 4. Data Hygiene, Preprocessing & Hardware Constraints

### 4.1 Hardware Profile
- **GPU**: NVIDIA GeForce GTX 1650 (**4095 MB VRAM**).
- **Execution Strategy**: PyTorch `2.7.1+cu118` with `torch.amp` mixed precision (`FP16`), `batch_size=16` with `grad_accum_steps=2` (effective batch size = `32`), keeping VRAM safely under ~2.5 GB during training and <300 MB during inference.

### 4.2 Input Preprocessing & Anatomical Constraints
- **Resolution**: `224 × 224` px (RGB 3-channel; grayscale OCT B-scans replicated across 3 channels).
- **Normalization**: `mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]` (`[0, 1] → [-1, 1]`) for Xception / InceptionV3, or ImageNet stats (`timm` resolved per-backbone via `timm.data.resolve_model_data_config`).
- **Anatomical Augmentation Guardrails**:
  - Allowed: `RandomHorizontalFlip(p=0.5)` (left/right eye bilateral symmetry), mild `RandomRotation(±10°)`, mild brightness/contrast jitter (`0.1`).
  - **Forbidden**: Vertical flips or large rotations (`>15°`), because retinal anatomy is strictly vertically ordered (vitreous top → inner retina → RPE → choroid bottom).
- **Batch Regularization**: **CutMix ($\alpha = 0.3$)** and **MixUp ($\alpha = 0.2$)** applied probabilistically during training.

---

## 5. Experimental & Ablation Plan (For Publication)

All models are trained on the **exact same audited, deduplicated, patient-disjoint split** (`seed = 42`):

1. **M1 — `InceptionV3`** (Pretrained baseline + standard aug) — *replicates Doc 1 baseline*
2. **M2 — `Xception`** (Pretrained + CutMix + MixUp) — *replicates Doc 1 best model*
3. **M3 — `Xception-CBAM` (Proposed)** (Pretrained Xception + Convolutional Block Attention Module + CutMix/MixUp + Clinical Cost-Sensitive Soft Loss)
4. **M4 — `ConvNeXt-Tiny`** (Modern pretrained hierarchical vision backbone + CutMix/MixUp + Cost-Sensitive Soft Loss)
5. **M5 — Calibrated Ensemble (`Xception-CBAM` + `ConvNeXt-Tiny`) + Temperature Scaling**

---

## 6. Industry-Standard Verification & Publication Metrics (FDA SaMD / ISO-IEC 25010 / GMLP)

1. **Data Integrity Audit**: Exact SHA-256 duplicate count = 0 across splits; Patient-ID overlap = 0 across `train`/`val`/`test`.
2. **Diagnostic Efficacy**: Accuracy, Macro/Weighted Precision, Recall, Specificity, F1, Cohen's $\kappa$, MCC, One-vs-Rest ROC-AUC & PR-AUC, **Expected Clinical Penalty Score**, and **95% Bootstrap CIs** ($B=1000$).
3. **Statistical Significance**: Paired **McNemar's test** ($p$-values) comparing Proposed Models vs. Doc 1 Baselines.
4. **Calibration Quality**: **ECE** (Expected Calibration Error), **MCE**, **Brier Score**, and Reliability Diagrams before vs. after Temperature Scaling.
5. **XAI Faithfulness**: Mean **Deletion AUC** (lower = better) and **Insertion AUC** (higher = better) across Grad-CAM and Occlusion Sensitivity on test samples.
6. **Stress & Edge Profiling**: Perturbation robustness ($\sigma=0.03, 0.08$ Gaussian noise, $\pm 20\%$ contrast, $\pm 10^\circ$ tilt, `112×112` downsampling), P50/P95/P99 inference latency, FPS, and corrupt/empty input boundary tests.

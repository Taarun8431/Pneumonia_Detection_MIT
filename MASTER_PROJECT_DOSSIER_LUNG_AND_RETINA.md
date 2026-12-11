# Multi-Modal Clinical AI Diagnostic, Triage & Explainability Platform (Pulmonary Chest X-Ray + Ophthalmic Retinal OCT)

> **Master Technical, Experimental & Publication Dossier (A-to-Z Reference)**  
> **Workspace Root:** `c:\Users\Taaru\OneDrive\Desktop\MIT\`  
> **Sub-Projects:** `pneumonia_xray_project/` (Lungs — CXR) & `retinal_oct_project/` (Retina — OCT)  
> **Compliance Frameworks:** FDA SaMD (Software as a Medical Device), GMLP (Good Machine Learning Practice), ISO/IEC 25010 Software Quality, IEEE 829 Robustness, CLAIM / CONSORT-AI Reporting Standards  

---

## Table of Contents
1. [Executive Summary & Unified Vision](#1-executive-summary--unified-vision)
2. [Literature Review, Research Gaps & Novelty Positioning](#2-literature-review-research-gaps--novelty-positioning)
3. [Hardware, Software & Environment Specification](#3-hardware-software--environment-specification)
4. [Unified System Architecture & Software Engineering Principles](#4-unified-system-architecture--software-engineering-principles)
5. [Module A — Pulmonary Chest X-Ray System (`pneumonia_xray_project`)](#5-module-a--pulmonary-chest-x-ray-system-pneumonia_xray_project)
6. [Module B — Ophthalmic Retinal OCT System (`retinal_oct_project`)](#6-module-b--ophthalmic-retinal-oct-system-retinal_oct_project)
7. [Complete Experimental Results, Calibration & Ablation Tables](#7-complete-experimental-results-calibration--ablation-tables)
8. [Quantitative XAI Faithfulness & Perturbation Stress Analysis](#8-quantitative-xai-faithfulness--perturbation-stress-analysis)
9. [Edge Performance, Latency & VRAM Profiling](#9-edge-performance-latency--vram-profiling)
10. [Automated Verification, Compliance Tests & End-to-End Validation](#10-automated-verification-compliance-tests--end-to-end-validation)
11. [Complete Repository & Artifact Directory Map](#11-complete-repository--artifact-directory-map)
12. [How to Run Everything (CLI, Training, Benchmarking & Web UI)](#12-how-to-run-everything-cli-training-benchmarking--web-ui)
13. [Conference Paper Writing Blueprint (Ready-to-Draft Guide)](#13-conference-paper-writing-blueprint-ready-to-draft-guide)

---

## 1. Executive Summary & Unified Vision

This repository implements a **Multi-Organ, Clinically Calibrated, Explainable Medical Imaging AI Platform** running in pure **PyTorch** on consumer edge hardware (**NVIDIA GeForce GTX 1650, 4 GB VRAM**). It integrates two independent, domain-specialized diagnostic pipelines behind one unified **Streamlit Clinical Dashboard**:

1. **Pulmonary Diagnostic Engine (`pneumonia_xray_project/`) — Chest X-Ray (CXR):**
   - **Task 1 (Binary Screening):** `Normal` vs. `Pneumonia` using medical-pretrained `DenseNet-121` (`torchxrayvision`, `densenet121-res224-all`) fine-tuned with recall-prioritized weighted cross-entropy (`99.74%` sensitivity / recall, `0.9456` ROC-AUC on `N = 624` test CXRs).
   - **Task 2 (3-Class Etiology):** `BACTERIAL_PNEUMONIA` vs. `NORMAL` vs. `VIRAL_PNEUMONIA` differentiation.
   - **Clinical Staging:** Automated **6-Zone Brixia & RALE Radiographic Severity Scoring (`RSS: 0–18`)** mapping Grad-CAM opacity localization into 4 clinical care stages (`Stage 0: Normal` → `Stage 3: Severe ICU`).

2. **Ophthalmic Diagnostic Engine (`retinal_oct_project/`) — 2D Retinal OCT:**
   - **Task (8-Class Retinal Disease Classification):** Classifies 2D Optical Coherence Tomography (OCT) macular B-scans across `AMD`, `CNV`, `CSR`, `DME`, `DR`, `DRUSEN`, `MH`, and `NORMAL` on a **forensically audited, leakage-free** `23,839`-image version of **Retinal OCT-C8**.
   - **Proposed Architecture:** Pretrained `InceptionV3`, `Xception`, and a novel **Residual CBAM-Enhanced Xception (`XceptionCBAM`)** trained with `CutMix` ($\alpha=0.3$) + `MixUp` ($\alpha=0.2$) + **Clinical Cost-Sensitive Soft-Target Loss**, combined into a **Post-Hoc Temperature-Scaled Dual-Backbone Ensemble (`InceptionV3 + Xception-CBAM`)** achieving **`97.50%` test accuracy**, **`0.9749` Macro-F1**, **`0.9989` ROC-AUC**, **`0.0082` ECE**, and **zero catastrophic `Urgent → Observation` misses (`0 / 350`)**.
   - **Clinical Triage & Uncertainty Gate:** 4-tier ophthalmology referral pathway (`Urgent`, `Semi-Urgent`, `Routine`, `Observation`) with De Fauw-inspired misclassification penalty scoring and predictive entropy uncertainty escalation.
   - **Multi-Method Quantitative XAI:** `Grad-CAM`, `Occlusion Sensitivity`, and `LIME` with quantitative causal faithfulness verification (**Deletion AUC** and **Insertion AUC**).

---

## 2. Literature Review, Research Gaps & Novelty Positioning

### 2.1 Reference Papers Studied
1. **Document 1 — Noor et al. (2025), *"RetinaVision: XAI-Driven Augmented Regulation for Precise Retinal Disease Classification using deep learning framework"*, IEEE WIECON-ECE 2025:**
   - Uses 24,000 2D OCT slices from **Retinal OCT Image Classification – C8** (8 classes, resized to `224×224` px).
   - Evaluates **Xception** (`95.25%` test acc, `97.03%` train acc) and **InceptionV3** (`94.82%` test acc, `97.83%` train acc) with **CutMix** ($\alpha=0.3$) and **MixUp** ($\alpha=0.2$), Adam (`lr=0.0001`), `categorical_crossentropy`, batch size `32`, `50` epochs, early stopping (`patience=10`).
   - Applies qualitative Grad-CAM, LIME, and Occlusion Sensitivity in a web prototype.
2. **Document 2 — De Fauw et al. (2018), *"Clinically applicable deep learning for diagnosis and referral in retinal disease"*, Nature Medicine:**
   - Two-stage 3D architecture on **private Moorfields Eye Hospital 3D OCT volumes** (`14,884` diagnostic volumes + `877` sparsely manually voxel-segmented scans across `15` tissue/artefact classes; `8` GPUs at batch size `1`/GPU).
   - Stage 1: 5× `3D U-Net` (`448×512×9` input); Stage 2: 5× `3D DenseNet` (`300×350×43` input) outputting **4 clinical referral tiers** (`Urgent`, `Semi-urgent`, `Routine`, `Observation only`) + 10 pathology probabilities.
   - Introduces a **Clinical Misclassification Penalty Matrix** (penalizing `Urgent → Observation` at `100` points vs. `Observation → Urgent` at `3` points) and demonstrates that ensembling eliminates clinically severe underdiagnosis errors.
3. **Pulmonary Clinical Benchmarks Referenced in `pneumonia_xray_project`:**
   - Cohen et al. (2020) — `torchxrayvision` / CXR pneumonia severity prediction.
   - Borghesi & Maroldi (2020) & Signoroni et al. (2021) — **Brixia 6-Zone Radiographic Severity Scoring** (`0–18` points).
   - Woo et al. (ECCV 2018) — **CBAM** (Convolutional Block Attention Module).
   - Guo et al. (ICML 2017) — **Temperature Scaling** calibration.
   - Petsiuk et al. (BMVC 2018) — **Deletion / Insertion AUC** XAI faithfulness metrics.

### 2.2 Compatibility Assessment: Why Doc 2 Cannot Be Used Verbatim & How We Adapted It
- **Hardware & Data Incompatibility of Doc 2:** De Fauw et al.'s `3D U-Net` (`448×512×9`) + `3D DenseNet` (`300×350×43×15` one-hot) requires 8 data-center GPUs, private Moorfields EHR 3D volumes, 877 sparsely segmented voxel volumes, and unreleased proprietary Google/DeepMind code. It cannot run on a 4 GB GTX 1650 or public 2D OCT datasets.
- **Our Solution:** Implement and surpass Document 1's 2D OCT framework in **PyTorch** (ensuring 100% stack compatibility with `pneumonia_xray_project` and eliminating TensorFlow/PyTorch GPU VRAM conflicts), while importing Document 2's **4-Tier Clinical Referral Taxonomy**, **Clinical Penalty Matrix**, and **Calibrated Ensembling** onto 2D OCT classification.

### 2.3 Four Scientific Gaps Solved for Conference Publication

| Gap in Prior 2D OCT Literature (*RetinaVision*, 2025) | Clinical / Scientific Impact | How Our Project Solves It |
| :--- | :--- | :--- |
| **1. Unaudited Raw Splits (Data Leakage & Label Collisions)** | Identical/near-identical images across `train`/`val`/`test` inflate accuracy; contradictory labels corrupt training. | **Forensic Audit & Cleaning:** SHA-256 + pixel MD5 + 64-bit perceptual dHash audit uncovered **144 exact duplicate groups (48 cross-split leaks)** and **7 cross-class label collisions (14 images)**; all removed (`23,839` unique scans remaining). |
| **2. Unweighted Loss & Missing Clinical Triage** | Treating missed sight-threatening `CNV` identically to `DRUSEN`/`NORMAL` risks irreversible vision loss. | **Clinical Cost-Sensitive Loss + 4-Tier Triage:** Weighted soft-target loss (`CNV=1.50`, `DME=1.35`) + De Fauw-inspired 4-tier referral & penalty matrix (`0` Urgent→Observation errors in ensemble). |
| **3. Overconfident, Uncalibrated Softmax Outputs** | Standard CNNs exhibit high Expected Calibration Error (ECE) and give no warning on ambiguous scans. | **Post-Hoc Temperature Scaling + Uncertainty Gate:** Validation-optimized scalar $T$ cuts ECE by `5–6×` (`~0.049 → ~0.008`), paired with normalized entropy / top-2 margin flags. |
| **4. Qualitative-Only XAI & No Stress Testing** | Pretty heatmaps do not prove causal lesion dependence or robustness to scanner noise / low-res telemedicine. | **Quantitative XAI & ISO/FDA Stress Suite:** Insertion/Deletion AUC proves causal localization; 8-condition perturbation testing reveals an unexpected **Gaussian speckle-noise collapse** (`14.3%–33.8%` at $\sigma=0.03$) missed by prior papers. |

---

## 3. Hardware, Software & Environment Specification

- **Operating System:** Windows (PowerShell 5.1)
- **Python Runtime:** `Python 3.13.2`
- **GPU Hardware:** `NVIDIA GeForce GTX 1650` (`4095 MB` VRAM, Turing TU117 architecture)
  - **Key Hardware Discovery:** Because GTX 1650 (TU117) lacks FP16 Tensor Cores, benchmarking 20 training steps of `Xception` showed **`FP16 AMP = 23.19 s`** vs. **`FP32 = 8.26 s` (`2.8×` faster in FP32)**. All training and evaluation were therefore standardized on **FP32** (`use_amp: false`).
  - **Windows DataLoader Discovery:** Multi-process `DataLoader(num_workers=4)` spawned duplicate PyTorch worker processes that exhausted system RAM (`DefaultCPUAllocator: not enough memory`). Solved cleanly by pre-caching `224×224` lossless RGB PNGs once and running `num_workers=0` (`pin_memory=False`).
- **Installed Core Packages:**
  - Deep Learning & Vision: `torch 2.7.1+cu118`, `torchvision 0.22.1+cu118`, `torchxrayvision 1.4.0`, `timm 1.0.31`
  - Explainability: `grad-cam 1.5.5`, `lime 0.2.0.1`
  - Image & Scientific Computing: `opencv-python 4.13.0.90`, `scikit-image 0.26.0`, `Pillow 11.2.1`, `numpy 2.2.6`, `scipy 1.15.3`, `scikit-learn 1.6.1`, `pandas 2.3.3`
  - Visualization, Config & UI: `matplotlib 3.10.3`, `seaborn 0.13.2`, `PyYAML 6.0.2`, `streamlit 1.53.1`, `kagglehub 1.0.0`
- **Offline Weight Caching:**
  - Chest X-Ray (`torchxrayvision`): cached locally in `.torchxrayvision/models_data/`
  - Retinal OCT (`timm` / HuggingFace): cached locally in `retinal_oct_project/.pretrained_cache/` with `HF_HUB_OFFLINE=1` fallback for 100% reproducible offline execution.

### 3.1 Complete Technology Stack & Engineering Rationale

| Layer | Technology / Tool | Exact Role in Platform | Engineering & Scientific Justification |
| :--- | :--- | :--- | :--- |
| **Core DL Framework** | **PyTorch `2.7.1+cu118`** | Model definition, FP32 training, Grad-CAM autograd hooks, L-BFGS calibration | Pure PyTorch across both CXR and OCT avoids TensorFlow/PyTorch VRAM contention on a 4 GB card and eliminates Keras serialization conflicts. |
| **CXR Pretraining** | **`torchxrayvision 1.4.0`** | `densenet121-res224-all` backbone for Chest X-rays | Trained on >80,000 medical CXRs (CheXpert, NIH, MIMIC-CXR); captures lung opacity textures far better than natural-image weights. |
| **OCT Backbones** | **`timm 1.0.31`** | `inception_v3`, `legacy_xception`, `convnext_tiny` backbones | `torchvision` lacks Xception; `timm` provides canonical Xception + InceptionV3 (supporting `224×224`) + ConvNeXt-Tiny under one API. |
| **Attention Mechanism** | **Custom `CBAM` (`nn.Module`)** | Residual Channel + Spatial Attention in `XceptionCBAM` | Lightweight (`~0.52M` params, `+0.04s` per 10 steps) attention refining focus on small localized macular lesions (drusen, fluid cysts). |
| **Calibration Engine** | **`scipy` / `torch.optim.LBFGS`** | Post-hoc Temperature Scaling ($T$) minimizing validation NLL | Non-parametric-head-preserving single-scalar calibration that reduces ECE ~`5–6×` without altering top-1 accuracy rankings. |
| **Explainable AI** | **Custom `GradCAM` / `OCTGradCAM`, `Occlusion`, `lime 0.2.0.1`** | Multi-method saliency overlays + Insertion/Deletion AUC | Combines fast gradient localization (Grad-CAM), perturbation verification (Occlusion), and superpixel evidence (LIME) with causal faithfulness scoring. |
| **Image & Array Ops** | **`OpenCV 4.13`, `Pillow 11.2`, `scikit-image 0.26`, `NumPy 2.2`** | Resizing, RGB/Gray conversion, Gaussian smoothing, Jet colormaps, dHash | Deterministic pixel pipelines; `compress_level=1` PNG caching avoids lossy re-compression artifacts during multi-model training. |
| **Statistics & Metrics** | **`scikit-learn 1.6`, `scipy 1.15`** | ROC/PR-AUC, $\kappa$, MCC, Bootstrap CIs, paired exact McNemar test | Meets FDA SaMD / CLAIM statistical reporting standards with 95% CIs and paired significance testing. |
| **Configuration** | **`PyYAML 6.0.2` + Frozen `@dataclass`** | Typed single source of truth (`configs/default.yaml`) | Enforces Dependency Inversion Principle: hyperparameters, paths, weights, and clinical penalty matrices are decoupled from training code. |
| **Frontend & Serving** | **`Streamlit 1.53.1`** | Unified dual-modality web interface (`app.py` + `oct_dashboard.py`) | Rapid interactive clinical UI with `@st.cache_resource` lazy model loading and `st.stop()` isolation between modalities. |
| **Dataset Ingestion** | **`kagglehub 1.0.0`** | Reproducible download of `obulisainaren/retinal-oct-c8` | Programmatic dataset extraction paired with SHA-256 / MD5 / dHash forensic verification. |

---

## 4. Unified System Architecture & Software Engineering Principles

Both modules follow strict **Separation of Concerns (SoC)**, **Dependency Inversion** (YAML/dataclass configuration in `retinal_oct_project/configs/default.yaml`), **Single Responsibility**, and **Lazy GPU Resource Management** so that only the active organ modality occupies the 4 GB GPU VRAM:

```text
                        ┌──────────────────────────────────────────────┐
                        │   Unified Streamlit Clinical Dashboard       │
                        │   pneumonia_xray_project/src/app.py          │
                        │   (Sidebar Modality Router + Lazy Loading)   │
                        └──────────────┬──────────────────┬────────────┘
                                       │                  │
         ┌─────────────────────────────▼───┐          ┌───▼──────────────────────────────┐
         │  MODALITY 1: PULMONARY (CXR)    │          │  MODALITY 2: OPHTHALMIC (OCT)    │
         │  pneumonia_xray_project/        │          │  retinal_oct_project/            │
         ├─────────────────────────────────┤          ├──────────────────────────────────┤
         │ • Input: 1-ch Grayscale 224×224 │          │ • Input: 3-ch RGB 224×224        │
         │ • Scaling: [-1024, 1024]        │          │ • Scaling: [-1, 1] (mean/std=0.5)│
         │ • Models: DenseNet-121          │          │ • Models: InceptionV3, Xception, │
         │   - Binary (Normal/Pneumonia)   │          │   XceptionCBAM + Calibrated Ens. │
         │   - 3-Class (Bact/Norm/Viral)   │          │ • Calibration: Temp Scaling (T)  │
         │ • Staging: 6-Zone Brixia/RALE   │          │ • Triage: 4-Tier Referral +      │
         │   (RSS 0–18, Stages 0–3)        │          │   Penalty Score + Entropy Gate   │
         │ • XAI: Grad-CAM (features)      │          │ • XAI: Grad-CAM + Occlusion +    │
         │                                 │          │   LIME + Deletion/Insertion AUC  │
         └─────────────────────────────────┘          └──────────────────────────────────┘
```

### 4.1 Exact Mathematical Formulations (For Publication Methods Section)

1. **CXR Hounsfield-Range Rescaling (`pneumonia_xray_project/src/utils.py`):**
   $$x_{\text{cxr}} = 2048 \cdot \text{clip}(x_{\text{gray}}, 0, 1) - 1024 \in [-1024, 1024]$$
2. **CXR Brixia Radiographic Severity Score (`pneumonia_xray_project/src/staging.py`):**
   $$\text{RSS} = \sum_{z \in \{\text{RUZ, RMZ, RLZ, LUZ, LMZ, LLZ}\}} s_z, \quad s_z \in \{0, 1, 2, 3\}, \quad \text{RSS} \in [0, 18]$$
3. **OCT Backbone Normalization (`retinal_oct_project/src/models/factory.py`):**
   $$x_{\text{oct}} = \frac{x_{\text{rgb}} - 0.5}{0.5} \in [-1, 1] \quad (\text{per RGB channel})$$
4. **Residual CBAM Attention (`retinal_oct_project/src/models/attention.py`):**
   $$M_c(F) = \sigma(\text{MLP}(\text{AvgPool}(F)) + \text{MLP}(\text{MaxPool}(F))), \quad F' = M_c(F) \odot F$$
   $$M_s(F') = \sigma(\text{Conv}_{7\times7}([\text{AvgPool}_c(F');\, \text{MaxPool}_c(F')])), \quad F_{\text{out}} = F + (M_s(F') \odot F')$$
5. **Augmented Regulation — CutMix ($\alpha=0.3$) & MixUp ($\alpha=0.2$) (`src/training/augmentations.py`):**
   - Label smoothing ($\epsilon = 0.05$, $K = 8$): $\tilde{y}_i = (1 - \epsilon)\mathbf{e}_{y_i} + \frac{\epsilon}{K}\mathbf{1}$
   - **MixUp:** $\lambda \sim \text{Beta}(0.2, 0.2)$, $\hat{x} = \lambda x_i + (1-\lambda)x_j$, $\hat{y} = \lambda \tilde{y}_i + (1-\lambda)\tilde{y}_j$
   - **CutMix:** $\lambda \sim \text{Beta}(0.3, 0.3)$, binary mask $M \in \{0,1\}^{H\times W}$ of area ratio $(1-\lambda_{\text{adj}})$, $\hat{x} = M \odot x_i + (1-M)\odot x_j$, $\hat{y} = \lambda_{\text{adj}}\tilde{y}_i + (1-\lambda_{\text{adj}})\tilde{y}_j$
6. **Clinical Cost-Sensitive Soft-Target Loss (`src/training/losses.py`):**
   $$\mathcal{L}_{\text{clinical}}(z, \hat{y}) = -\frac{1}{B}\sum_{b=1}^{B} \left(\sum_{k=1}^{K} \hat{y}_{b,k} w_k\right) \sum_{k=1}^{K} \hat{y}_{b,k} \log \text{softmax}(z_b)_k$$
   where $w = [1.15_{\text{AMD}},\, 1.50_{\text{CNV}},\, 1.10_{\text{CSR}},\, 1.35_{\text{DME}},\, 1.15_{\text{DR}},\, 1.10_{\text{DRUSEN}},\, 1.15_{\text{MH}},\, 1.00_{\text{NORMAL}}]$.
7. **Post-Hoc Temperature Scaling & Calibration Metrics (`src/calibration/temperature_scaling.py`):**
   $$\hat{p}_T = \text{softmax}(z / T), \quad T^* = \arg\min_{T > 0} \left(-\frac{1}{N_{\text{val}}}\sum_{i=1}^{N_{\text{val}}} \log \hat{p}_{T,i,y_i}\right)$$
   $$\text{ECE} = \sum_{m=1}^{15} \frac{|B_m|}{N}\left|\text{acc}(B_m) - \text{conf}(B_m)\right|, \quad \text{Brier} = \frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{K}(\hat{p}_{i,k} - \mathbb{I}[y_i = k])^2$$
8. **Normalized Predictive Entropy & Clinical Penalty Score (`src/triage/clinical_triage.py`):**
   $$H_{\text{norm}}(p) = -\frac{1}{\ln K}\sum_{k=1}^{K} p_k \ln p_k \in [0, 1], \quad \bar{P}_{\text{clin}} = \frac{1}{N}\sum_{i=1}^{N} C[\text{tier}(y_i),\, \text{tier}(\hat{y}_i)]$$
9. **Statistical Significance & XAI Faithfulness (`src/evaluation/metrics.py`, `src/xai/faithfulness.py`):**
   - **McNemar's Exact Test:** Two-sided binomial test on discordant pairs $(n_{A\text{ only}}, n_{B\text{ only}})$ under $H_0: p = 0.5$.
   - **95% Bootstrap CI:** $1,000$ resamples with replacement (`seed=42`), reporting $[2.5\text{th}, 97.5\text{th}]$ percentiles.
   - **Deletion / Insertion AUC:** Trapezoidal integral over $20$ saliency-ordered pixel masking/insertion steps ($0\% \to 100\%$).

### 4.2 Checkpoint, Calibration & Configuration Schemas
- **Saved Checkpoint (`.pt` dict):** `model_state_dict`, `model_name`, `run_name`, `classes`, `mean`, `std`, `image_size`, `epoch`, `val_loss`, `val_macro_f1`, `aug_mode`, `cost_sensitive`, `seed`.
- **Saved Calibration Metadata (`_calibration.json`):** `run_name`, `model_name`, `optimal_temperature`, `val_before_calibration` (`ece`, `mce`, `brier_score`, `nll`), `val_after_calibration` (`ece`, `mce`, `brier_score`, `nll`).

---

## 5. Module A — Pulmonary Chest X-Ray System (`pneumonia_xray_project`)

### 5.1 Datasets (`MAHE DATASET/chest_xray` & `chest_xray_3class`)
1. **Binary Dataset (`chest_xray`, Total = `5,856` JPEG CXRs):**
   - `train`: `NORMAL = 1,341`, `PNEUMONIA = 3,875` (`5,216`)
   - `val`: `NORMAL = 8`, `PNEUMONIA = 8` (`16`)
   - `test`: `NORMAL = 234`, `PNEUMONIA = 390` (`624`)
   - **Image Properties (600-image audit):** `100%` grayscale `L` mode (`600/600`), width `968–2890` px, height `592–2534` px.
   - **Patient ID & Zero-Leakage Convention:** Filenames encode patient IDs (`person100_bacteria_475.jpeg` → `person100`, `IM-0001-0001.jpeg` → `IM-0001`). `industry_standard_tests.py` Suite 1 verifies **0 overlapping patient IDs** across `train` and `test`.
2. **3-Class Etiology Dataset (`chest_xray_3class`, Total = `5,856` JPEG CXRs):**
   - **Derivation (`src/reorganize_dataset.py`):** Programmatically copied from `chest_xray` by parsing filename etiology tags (`_bacteria_` → `BACTERIAL_PNEUMONIA`, `_virus_` → `VIRAL_PNEUMONIA`, `NORMAL` → `NORMAL`).
   - `train`: `BACTERIAL_PNEUMONIA = 2,530`, `NORMAL = 1,341`, `VIRAL_PNEUMONIA = 1,345` (`5,216`)
   - `val`: `BACTERIAL_PNEUMONIA = 8`, `NORMAL = 8`, `VIRAL_PNEUMONIA = 0` (`16`) — *because `val` lacks viral samples, `src/train_3class.py` validates against `chest_xray_3class/test`.*
   - `test`: `BACTERIAL_PNEUMONIA = 242`, `NORMAL = 234`, `VIRAL_PNEUMONIA = 148` (`624`)
   - **Image Properties (600-image audit):** `574` grayscale `L` + `26` `RGB` mode, width `482–2093` px, height `189–1816` px.
3. **Local CLI / Unit-Test Samples (`pneumonia_xray_project/datasets/`):**
   - Contains `test/NORMAL/IM-0001-0001.jpeg` (`1` scan) and `test/PNEUMONIA/person100_bacteria_475.jpeg` (`1` scan) for fast offline smoke testing (`inference.py`, `gradcam.py`, `test_suite.py`).

### 5.2 Preprocessing & Model Architectures
- **Preprocessing (`src/utils.py`):** Loads image as grayscale, resizes to `224 × 224`, clips to `[0, 1]`, maps to Hounsfield-like range **`[-1024, 1024]`** via `(img * 2048) - 1024`, shapes as `(1, 1, 224, 224)`.
- **Backbone:** `xrv.models.DenseNet(weights="densenet121-res224-all")` pretrained on large-scale chest X-ray cohorts (CheXpert, NIH ChestX-ray14, MIMIC-CXR, etc.), `6,949,634` parameters (~`28 MB` weights).
  - **Binary Head (`models/fine_tuned_pneumonia.pt`):** `nn.Linear(in_features, 2)` → `["Normal", "Pneumonia"]`.
  - **3-Class Head (`models/fine_tuned_3class_pneumonia.pt`):** `nn.Linear(in_features, 3)` → `["BACTERIAL_PNEUMONIA", "NORMAL", "VIRAL_PNEUMONIA"]`.
- **Training Strategy (`src/train.py`, `src/train_3class.py`):**
  - Transforms: `Resize((224, 224))`, `RandomHorizontalFlip`, `RandomRotation(15)`, `ColorJitter(0.1, 0.1)`, `[-1024, 1024]` scaling.
  - Optimizer: `Adam` (`lr = 1e-4`), `batch_size = 16`, `epochs = 5`.
  - Loss: Recall-prioritized weighted `CrossEntropyLoss` (`[1.0, 3.0]` for binary; `[3.0, 1.0, 3.0]` for 3-class). Best weights selected by maximum Recall.

### 5.3 Explainable AI & 6-Zone Brixia Radiographic Staging (`src/gradcam.py`, `src/staging.py`)
- **Grad-CAM:** Hooks `model.features` (converting `inplace=True` ReLUs to `False`), pools spatial gradients, applies ReLU, normalizes to `[0, 1]`, zeroes activations `< 0.2`, applies `15×15` Gaussian blur, and blends (`0.6` Jet heatmap + `0.4` CXR).
- **6-Zone Anatomical Grid (`ZONES_CONFIG`):**
  - `RUZ` (Right Upper: `y 0.12–0.38, x 0.08–0.46`), `RMZ` (Right Mid: `0.38–0.65, 0.08–0.46`), `RLZ` (Right Lower: `0.65–0.90, 0.08–0.46`)
  - `LUZ` (Left Upper: `0.12–0.38, 0.54–0.92`), `LMZ` (Left Mid: `0.38–0.65, 0.54–0.92`), `LLZ` (Left Lower: `0.65–0.90, 0.54–0.92`)
- **Per-Zone Brixia Score (`0–3`, active threshold `>= 0.20`):**
  - `0 (Clear)`: `< 10%` active pixels
  - `1 (Mild)`: `< 30%` active pixels or `mean_density < 0.35`
  - `2 (Moderate)`: `< 60%` active pixels
  - `3 (Severe)`: `>= 60%` active pixels
- **Radiographic Severity Score (`RSS = sum of 6 zones`, `0–18`) & 4 Clinical Stages:**
  - **Stage 0 (Normal / Healthy):** `p_pneumonia < 0.50` or (`RSS <= 1` and `lung_involvement < 5%`) → Outpatient / Healthy baseline.
  - **Stage 1 (Mild / Early Infiltration):** `lung_involvement < 25%` or `RSS <= 5` → Outpatient / Home Isolation.
  - **Stage 2 (Moderate / Lobar Consolidation):** `lung_involvement <= 50%` or `RSS <= 11` → Inpatient Hospital Ward Admission.
  - **Stage 3 (Severe / Critical Multilobar):** `lung_involvement > 50%` and `RSS > 11` → Urgent ICU Escalation.

### 5.4 Verified Binary CXR Performance (`N = 624` Test Set, `industry_standard_tests.py`)
- **Patient Leakage Audit (`Suite 1`):** `0` overlapping patient IDs between train and test.
- **Diagnostic Metrics (`Suite 2`):**
  - **Sensitivity (Recall):** **`99.74%`** (`TP = 389`, `FN = 1` out of `390` pneumonia cases)
  - **Negative Predictive Value (NPV):** **`98.33%`**
  - **Specificity:** **`25.21%`** (`TN = 59`, `FP = 175`)
  - **Positive Predictive Value (PPV):** **`68.97%`**
  - **Overall Accuracy:** **`71.79%`**
  - **ROC-AUC:** **`0.9456`** | **PR-AUC:** **`0.9571`** | **F2-Score:** **`0.9157`** | **MCC:** **`0.4098`**
- **Perturbation Stress Robustness (`Suite 3`, Pneumonia Recall / Accuracy):**
  - Clean Baseline: `99.74%` / `71.79%`
  - Sensor Noise ($\sigma=0.03$): `99.74%` / `83.81%` | Sensor Noise ($\sigma=0.08$): `100.00%` / `62.50%`
  - Overexposure (`+20%`): `99.74%` / `73.56%` | Underexposure (`-20%`): `99.74%` / `67.79%`
  - Tilt (`+10°`): `99.74%` / `76.92%` | Tilt (`-10°`): `99.74%` / `77.08%`
  - Low-Resolution (`112×112`): `100.00%` / `62.50%`
- **Latency & VRAM (`Suite 4`):** `P50 = 21.65 ms`, `P95 = 33.86 ms`, `P99 = 38.65 ms`, `Mean = 22.59 ± 4.26 ms`, `44.3 FPS`, `41.38 MB` allocated / `220.00 MB` peak reserved VRAM.
- **Note on 3-Class Etiology Model:** `fine_tuned_3class_pneumonia.pt` is trained via `src/train_3class.py` and integrated into `src/app.py` (predicting Bacterial vs. Viral when `p_pneumonia > 0.5`), with `src/evaluate_3class.py` provided for evaluation.

---

## 6. Module B — Ophthalmic Retinal OCT System (`retinal_oct_project`)

### 6.1 Target Disease Taxonomy (8 Classes)
1. **`CNV` (Choroidal Neovascularization):** Subretinal neovascular membranes / fibrovascular PED with exudation; rapid irreversible vision loss risk.
2. **`DME` (Diabetic Macular Edema):** Intraretinal cystoid fluid pockets and macular thickening in diabetes.
3. **`AMD` (Age-Related Macular Degeneration):** RPE atrophy/degeneration and macular structural disruption.
4. **`DR` (Diabetic Retinopathy):** Diabetic retinal layer disorganization and microvascular exudates.
5. **`CSR` (Central Serous Retinopathy):** Subretinal fluid accumulation causing neurosensory retinal detachment.
6. **`MH` (Macular Hole):** Partial- or full-thickness structural crater/defect in the foveal retina.
7. **`DRUSEN`:** Sub-RPE acellular deposits along Bruch's membrane (early dry AMD marker).
8. **`NORMAL`:** Healthy foveal pit and intact retinal layers.

### 6.2 Forensic Dataset Audit & Cleaning (`Retinal OCT-C8`)
- **Source:** Kaggle `obulisainaren/retinal-oct-c8` (`1.42 GB` archive), extracted to `MAHE DATASET/retinal_oct_c8/raw/RetinalOCT_Dataset/RetinalOCT_Dataset/{train,val,test}` via `kagglehub`. *(Document 2's Moorfields 3D OCT dataset of `14,884` diagnostic volumes + `877` voxel-segmented scans is excluded because it is non-public clinical EHR data requiring Moorfields ethical approval.)*
- **Filename Convention:** Anonymized sequential filenames (`<class>_<split>_<id>.jpg`, e.g., `amd_test_1001.jpg`, `cnv_train_1001.jpg`); patient IDs are stripped, making cryptographic + perceptual duplicate hashing mandatory.
- **Raw Dataset Findings (`src/data/audit_dataset.py` → `reports/dataset_audit_report.json`):**
  - Total raw valid images: **`24,000`** (`0` corrupt images; `train: 18,400`, `val: 2,800`, `test: 2,800`, strictly `2,300 / 350 / 350` per class).
  - **Image Modes:** Mixed **`12,000` grayscale (`L`)** and **`12,000` `RGB`**.
  - **Resolutions:** Width `384–1536` px (median `750.0`), Height `496–586` px (median `500.0`).
  - **Duplicates & Leakage Found in Raw Dataset:**
    - **144** exact byte/pixel duplicate groups (**48** cross-split leak groups, e.g., `cnv_test_1002.jpg == cnv_train_2822.jpg`, `cnv_test_1066.jpg == cnv_train_1105.jpg`, `cnv_test_1071.jpg == cnv_train_1193.jpg`).
    - **153** perceptual 64-bit dHash duplicate groups (`154` extra copies, **49** cross-split leak groups; duplicate occurrences concentrated in `DRUSEN` = 142, `CNV` = 87, `DME` = 68, `NORMAL` = 10).
    - **7 Exact Cross-Class Label Collision Pairs (`14` conflicting images dropped):**
      1. `train/CNV/cnv_train_2520.jpg` ↔ `train/DRUSEN/drusen_train_2364.jpg`
      2. `train/CNV/cnv_train_2796.jpg` ↔ `train/DRUSEN/drusen_train_2583.jpg`
      3. `train/CNV/cnv_train_2798.jpg` ↔ `train/DRUSEN/drusen_train_2587.jpg`
      4. `train/DRUSEN/drusen_train_1573.jpg` ↔ `train/NORMAL/normal_train_1600.jpg`
      5. `train/DRUSEN/drusen_train_1787.jpg` ↔ `train/NORMAL/normal_train_1744.jpg`
      6. `train/DRUSEN/drusen_train_2979.jpg` ↔ `val/CNV/cnv_val_1311.jpg` *(cross-split + cross-class leak)*
      7. `train/DRUSEN/drusen_train_3003.jpg` ↔ `val/CNV/cnv_val_1310.jpg` *(cross-split + cross-class leak)*
- **Cleaning Pipeline (`src/data/clean_and_split.py` → `reports/clean_dataset_audit.json` & `clean_splits.csv`):**
  1. Dropped all **`14`** label-conflicting images.
  2. Retained exactly 1 canonical copy per unique `sha256` / `pixel_md5` / `dhash` prioritizing `test > val > train`, removing **`147`** redundant duplicate copies.
  3. Verified **`23,839` strictly unique images** (`post_clean_unique_sha256 = post_clean_unique_pixel_md5 = post_clean_unique_dhash = 23,839`):
     - **`train` (`18,250`):** `AMD=2300`, `CNV=2257`, `CSR=2300`, `DME=2269`, `DR=2300`, `DRUSEN=2228`, `MH=2300`, `NORMAL=2296`
     - **`val` (`2,792`):** `AMD=350`, `CNV=347`, `CSR=350`, `DME=348`, `DR=350`, `DRUSEN=348`, `MH=350`, `NORMAL=349`
     - **`test` (`2,797`):** `AMD=350`, `CNV=350`, `CSR=350`, `DME=349`, `DR=350`, `DRUSEN=349`, `MH=350`, `NORMAL=349`
  4. Standardized all `23,839` scans into **`224 × 224` lossless 3-channel RGB PNGs** (`src/data/prepare_224_cache.py` → `reports/clean_splits_224.csv`).
  5. **Manifest Schema (`clean_splits.csv` / `clean_splits_224.csv`):** Columns `split, class, path, width, height, mode, sha256, pixel_md5, dhash`.

### 6.3 Model Architectures & Training Protocol
- **Backbones (`src/models/factory.py`):**
  1. `baseline_inception_v3`: `timm` `inception_v3` (`21,801,960` params, `dropout=0.2`, target Grad-CAM layer `Mixed_7c`).
  2. `baseline_xception`: `timm` `legacy_xception` (`20,823,344` params, `dropout=0.2`, target Grad-CAM layer `act4`).
  3. `proposed_xception_cbam_clinical` (**`XceptionCBAM`**, `21,347,730` params): `legacy_xception` features (`[B, 2048, 7, 7]`) + residual **CBAM** (`ChannelAttention(2048, reduction=16)` + `SpatialAttention(kernel_size=7)`), `feats + cbam(feats)` → Global Average Pooling → `Dropout(0.2)` → `Linear(2048, 8)`. Target Grad-CAM layer: `model.cbam`.
  4. `proposed_calibrated_ensemble`: Equal-weight average (`0.5 / 0.5`) of post-hoc temperature-scaled probabilities from `baseline_inception_v3` ($T=0.6968$) and `proposed_xception_cbam_clinical` ($T=0.7082$). *(Note: `convnext_tiny` is also implemented in `factory.py`, benchmarked at `12.89s / 10 steps` vs `3.98s` for `xception_cbam`.)*
- **Preprocessing & Anatomically Safe Spatial Augmentations (`src/data/dataset.py`):**
  - `Resize((224, 224))`, `RandomHorizontalFlip(p=0.5)`, `RandomRotation(±10°)`, `ColorJitter(brightness=0.1, contrast=0.1)`, normalized with `mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)` (`[-1, 1]`).
  - Vertical flips are strictly forbidden to preserve anatomical retinal layer order (vitreous top → choroid bottom).
- **Augmented Regularization (`src/training/augmentations.py`):**
  - `CutMixMixUpRegulator`: applied with `mix_prob = 0.5`, switching evenly (`cutmix_switch_prob = 0.5`) between **CutMix ($\alpha = 0.3$)** and **MixUp ($\alpha = 0.2$)** with **label smoothing ($\epsilon = 0.05$)**.
- **Loss & Optimization (`src/training/losses.py`, `src/training/trainer.py`):**
  - Baselines: unweighted soft-target cross-entropy.
  - Proposed (`XceptionCBAM`): `ClinicalCostSensitiveLoss` weighting samples by soft-target clinical urgency (`CNV=1.50`, `DME=1.35`, `AMD=1.15`, `DR=1.15`, `MH=1.15`, `CSR=1.10`, `DRUSEN=1.10`, `NORMAL=1.00`).
  - Optimizer: `AdamW` (`lr = 1e-4`, `weight_decay = 1e-5`), `CosineAnnealingLR` (`eta_min = 1e-6`), `batch_size = 16`, `grad_accum_steps = 2` (effective batch size = `32`), FP32 (`seed = 42`), checkpointed on minimum validation loss (`patience = 4`).
- **Post-Hoc Calibration (`src/calibration/temperature_scaling.py`):**
  - Fits scalar Temperature $T$ via L-BFGS on validation logits minimizing NLL: $\hat{p} = \text{softmax}(z / T)$.
- **Clinical Referral Triage & Uncertainty Gate (`src/triage/clinical_triage.py`):**
  - **4 Tiers:** `Urgent` (`CNV`), `Semi-Urgent` (`DME`), `Routine` (`AMD`, `DR`, `CSR`, `MH`, `DRUSEN`), `Observation` (`NORMAL`).
  - **Uncertainty Gate:** Flags scans when normalized Shannon entropy $\ge 0.55$ or top-2 probability margin $\le 0.20$; adds an explicit escalation alert if `CNV` or `DME` is runner-up with $\ge 20\%$ probability.
  - **Clinical Misclassification Penalty Matrix (True \ Pred `[Urgent, Semi-Urgent, Routine, Observation]`):**
    - `Urgent`: `[0, 4, 16, 100]`
    - `Semi-Urgent`: `[1, 0, 4, 16]`
    - `Routine`: `[2, 1, 0, 4]`
    - `Observation`: `[3, 2, 1, 0]`

---

## 7. Complete Experimental Results, Calibration & Ablation Tables

### 7.1 Training Convergence Histories (Clean Validation Set, `N = 2,792`)

**`baseline_inception_v3` (10 epochs, early stopping triggered at epoch 10, best at epoch 6):**
- Ep 1 (`579.7s`): TrainLoss `0.8966`, ValLoss `0.2005`, ValAcc `95.70%`, ValF1 `0.9568`, CNV Rec `91.35%`
- Ep 2 (`534.6s`): TrainLoss `0.6633`, ValLoss `0.1703`, ValAcc `95.85%`, ValF1 `0.9582`, CNV Rec `91.07%`
- Ep 3 (`466.9s`): TrainLoss `0.6355`, ValLoss `0.1805`, ValAcc `95.59%`, ValF1 `0.9558`, CNV Rec `84.15%`
- Ep 4 (`462.9s`): TrainLoss `0.5986`, ValLoss `0.1442`, ValAcc `96.67%`, ValF1 `0.9666`, CNV Rec `93.08%`
- Ep 5 (`465.5s`): TrainLoss `0.5691`, ValLoss `0.1548`, ValAcc `96.42%`, ValF1 `0.9641`, CNV Rec `89.91%`
- **Ep 6 (`463.6s`, Best):** TrainLoss `0.5714`, ValLoss **`0.1293`**, ValAcc `97.17%`, ValF1 `0.9716`, CNV Rec `91.93%`
- Ep 7–10 (`430–443s/ep`): ValAcc `97.03%–97.39%`, ValLoss `0.1307–0.1583`.
- **Val Calibration:** $T = 0.6968$, ECE `0.0493 → 0.0073`, Brier `0.0457 → 0.0441`, NLL `0.1293 → 0.0945`.

**`baseline_xception` (6 epochs, best at epoch 3):**
- Ep 1 (`764.5s`): TrainLoss `0.7674`, ValLoss `0.1966`, ValAcc `96.20%`, ValF1 `0.9618`, CNV Rec `87.32%`
- Ep 2 (`761.4s`): TrainLoss `0.5913`, ValLoss `0.1538`, ValAcc `96.63%`, ValF1 `0.9662`, CNV Rec `87.90%`
- **Ep 3 (`759.8s`, Best):** TrainLoss `0.5732`, ValLoss **`0.1226`**, ValAcc `97.42%`, ValF1 `0.9741`, CNV Rec `93.37%`
- Ep 4 (`764.4s`): TrainLoss `0.5462`, ValLoss `0.1452`, ValAcc `96.85%`, ValF1 `0.9683`, CNV Rec `85.88%`
- Ep 5 (`759.0s`): TrainLoss `0.5210`, ValLoss `0.1300`, ValAcc `97.42%`, ValF1 `0.9741`, CNV Rec `91.35%`
- Ep 6 (`756.9s`): TrainLoss `0.5261`, ValLoss `0.1239`, ValAcc `97.49%`, ValF1 `0.9748`, CNV Rec `93.08%`
- **Val Calibration:** $T = 0.7282$, ECE `0.0412 → 0.0068`, Brier `0.0437 → 0.0426`, NLL `0.1226 → 0.0956`.

**`proposed_xception_cbam_clinical` (6 epochs, best at epoch 5):**
- Ep 1 (`764.3s`): TrainLoss `0.9097`, ValLoss `0.1641`, ValAcc `96.13%`, ValF1 `0.9610`, CNV Rec `92.51%`
- Ep 2 (`761.9s`): TrainLoss `0.7050`, ValLoss `0.1850`, ValAcc `95.81%`, ValF1 `0.9574`, CNV Rec **`97.41%`**
- Ep 3 (`763.3s`): TrainLoss `0.6912`, ValLoss `0.1321`, ValAcc `96.96%`, ValF1 `0.9693`, CNV Rec `96.54%`
- Ep 4 (`760.1s`): TrainLoss `0.6535`, ValLoss `0.1369`, ValAcc `97.39%`, ValF1 `0.9737`, CNV Rec `95.39%`
- **Ep 5 (`757.8s`, Best):** TrainLoss `0.6253`, ValLoss **`0.1241`**, ValAcc `97.49%`, ValF1 `0.9748`, CNV Rec `92.22%`
- Ep 6 (`757.7s`): TrainLoss `0.6318`, ValLoss `0.1298`, ValAcc `97.60%`, ValF1 `0.9759`, CNV Rec `94.81%`
- **Val Calibration:** $T = 0.7082$, ECE `0.0486 → 0.0064`, Brier `0.0415 → 0.0398`, NLL `0.1241 → 0.0915`.

### 7.2 Main Benchmark Comparison on Leakage-Free Test Set (`N = 2,797`)

| Metric | Noor et al. (2025) Xception *(Raw Split)* | `baseline_inception_v3` *(Clean)* | `baseline_xception` *(Clean)* | `proposed_xception_cbam_clinical` *(Clean)* | **`proposed_calibrated_ensemble`** *(Clean)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Test Accuracy (%)** | `95.25` | `97.25` | `97.21` | `97.32` | **`97.50`** |
| **95% Bootstrap CI** | — | `[96.60, 97.82]` | `[96.57, 97.78]` | `[96.71, 97.85]` | **`[96.89, 98.07]`** |
| **Macro-F1** | — | `0.9724` | `0.9721` | `0.9731` | **`0.9749`** |
| **Macro Specificity** | — | `0.9961` | `0.9960` | `0.9962` | **`0.9964`** |
| **Cohen's Kappa ($\kappa$)** | — | `0.9685` | `0.9681` | `0.9694` | **`0.9714`** |
| **MCC** | — | `0.9686` | `0.9682` | `0.9694` | **`0.9714`** |
| **Macro ROC-AUC (OvR)** | — | `0.9981` | `0.9979` | `0.9983` | **`0.9989`** |
| **Macro PR-AUC** | — | `0.9907` | `0.9886` | `0.9908` | **`0.9937`** |
| **Test ECE (Pre → Post)** | — | `0.0469 → 0.0081` | `0.0410 → 0.0097` | `0.0500 → 0.0080` | **`0.0082`** |
| **Test Brier Score (Post)** | — | `0.0442` | `0.0441` | `0.0420` | **`0.0387`** |
| **Test NLL (Post)** | — | `0.1007` | `0.0987` | `0.0918` | **`0.0828`** |
| **Clinical Penalty (Total / Avg)** | — | `575 / 0.206` | `633 / 0.226` | `715 / 0.256` | **`536 / 0.192`** |
| **Urgent (`CNV`) → Observation Misses** | — | **`0`** | **`0`** | `1` | **`0`** |

### 7.3 Per-Class Test Performance of Proposed `proposed_calibrated_ensemble` (`N = 2,797`)

| Class | Support | Precision | Recall (Sensitivity) | Specificity | F1-Score | ROC-AUC (OvR) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AMD** | `350` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **CNV** | `350` | `0.9618` | `0.9343` | `0.9947` | `0.9478` | `0.9981` | `0.9873` |
| **CSR** | `350` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **DME** | `349` | `0.9679` | `0.9513` | `0.9955` | `0.9595` | `0.9976` | `0.9903` |
| **DR** | `350` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **DRUSEN** | `349` | `0.9341` | `0.9341` | `0.9906` | `0.9341` | `0.9968` | `0.9821` |
| **MH** | `350` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **NORMAL** | `349` | `0.9370` | `0.9799` | `0.9906` | `0.9580` | `0.9989` | `0.9903` |

*(4-Tier Triage Confusion Matrix for `proposed_calibrated_ensemble`: Urgent `[327, 5, 18, 0]`, Semi-Urgent `[7, 332, 2, 8]`, Routine `[6, 2, 1726, 15]`, Observation `[0, 4, 3, 342]`.)*

### 7.4 Paired McNemar Significance Tests (`N = 2,797`)
- `baseline_xception` vs `baseline_inception_v3`: `27` vs `28` discordant pairs (`p = 1.0000`).
- `proposed_xception_cbam_clinical` vs `baseline_xception`: `23` vs `20` discordant pairs (`p = 0.7608`).
- `proposed_calibrated_ensemble` vs `baseline_xception`: `27` vs `19` discordant pairs (`p = 0.3020`).

### 7.5 Full Confusion Matrices (Test Sets)

**A. Chest X-Ray Binary Confusion Matrix (`N = 624`):**
- `Actual NORMAL (234)`: `TN = 59`, `FP = 175`
- `Actual PNEUMONIA (390)`: `FN = 1`, `TP = 389`

**B. Retinal OCT 8×8 Test Confusion Matrices (`N = 2,797`, Class Order: `AMD, CNV, CSR, DME, DR, DRUSEN, MH, NORMAL`):**
- **`baseline_inception_v3` (Acc = `97.25%`):**
  - `AMD`: `[350, 0, 0, 0, 0, 0, 0, 0]` | `CNV`: `[0, 327, 0, 6, 0, 17, 0, 0]` | `CSR`: `[0, 0, 350, 0, 0, 0, 0, 0]` | `DME`: `[0, 8, 0, 329, 0, 1, 0, 11]`
  - `DR`: `[0, 0, 0, 0, 350, 0, 0, 0]` | `DRUSEN`: `[0, 8, 0, 2, 0, 325, 0, 14]` | `MH`: `[0, 0, 0, 0, 0, 0, 350, 0]` | `NORMAL`: `[0, 0, 0, 7, 0, 3, 0, 339]`
- **`baseline_xception` (Acc = `97.21%`):**
  - `AMD`: `[350, 0, 0, 0, 0, 0, 0, 0]` | `CNV`: `[0, 323, 0, 9, 0, 18, 0, 0]` | `CSR`: `[0, 0, 350, 0, 0, 0, 0, 0]` | `DME`: `[0, 5, 0, 328, 0, 3, 0, 13]`
  - `DR`: `[0, 0, 0, 0, 350, 0, 0, 0]` | `DRUSEN`: `[0, 8, 0, 1, 0, 325, 0, 15]` | `MH`: `[0, 0, 0, 0, 0, 0, 350, 0]` | `NORMAL`: `[0, 0, 0, 1, 0, 5, 0, 343]`
- **`proposed_xception_cbam_clinical` (Acc = `97.32%`):**
  - `AMD`: `[350, 0, 0, 0, 0, 0, 0, 0]` | `CNV`: `[0, 324, 0, 5, 0, 20, 0, 1]` | `CSR`: `[0, 0, 350, 0, 0, 0, 0, 0]` | `DME`: `[0, 8, 0, 327, 0, 3, 0, 11]`
  - `DR`: `[0, 0, 0, 0, 350, 0, 0, 0]` | `DRUSEN`: `[0, 6, 0, 1, 0, 328, 0, 14]` | `MH`: `[0, 0, 0, 0, 0, 0, 350, 0]` | `NORMAL`: `[0, 0, 0, 4, 0, 2, 0, 343]`
- **`proposed_calibrated_ensemble` (Acc = `97.50%`):**
  - `AMD`: `[350, 0, 0, 0, 0, 0, 0, 0]` | `CNV`: `[0, 327, 0, 5, 0, 18, 0, 0]` | `CSR`: `[0, 0, 350, 0, 0, 0, 0, 0]` | `DME`: `[0, 7, 0, 332, 0, 2, 0, 8]`
  - `DR`: `[0, 0, 0, 0, 350, 0, 0, 0]` | `DRUSEN`: `[0, 6, 0, 2, 0, 326, 0, 15]` | `MH`: `[0, 0, 0, 0, 0, 0, 350, 0]` | `NORMAL`: `[0, 0, 0, 4, 0, 3, 0, 342]`

**C. 4-Tier Clinical Referral Triage Confusion Matrices (`Urgent, Semi-Urgent, Routine, Observation`):**
- `baseline_inception_v3`: `[[327, 6, 17, 0], [8, 329, 1, 11], [8, 2, 1725, 14], [0, 7, 3, 339]]` (Penalty = `575`)
- `baseline_xception`: `[[323, 9, 18, 0], [5, 328, 3, 13], [8, 1, 1725, 15], [0, 1, 5, 343]]` (Penalty = `633`)
- `proposed_xception_cbam_clinical`: `[[324, 5, 20, 1], [8, 327, 3, 11], [6, 1, 1728, 14], [0, 4, 2, 343]]` (Penalty = `715`)
- `proposed_calibrated_ensemble`: `[[327, 5, 18, 0], [7, 332, 2, 8], [6, 2, 1726, 15], [0, 4, 3, 342]]` (Penalty = **`536`**)

---

## 8. Quantitative XAI Faithfulness & Perturbation Stress Analysis

### 8.1 Quantitative XAI Faithfulness (`N = 24` stratified test scans, `3/class`)
| Model | Grad-CAM Deletion AUC ↓ | Grad-CAM Insertion AUC ↑ | Occlusion Deletion AUC ↓ | Occlusion Insertion AUC ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_inception_v3` | **`0.3320`** | **`0.7658`** | `0.3745` | `0.6501` |
| `baseline_xception` | `0.4339` | `0.7531` | **`0.3743`** | **`0.6875`** |
| `proposed_xception_cbam_clinical` | `0.4440` | `0.7361` | `0.3819` | `0.6155` |

### 8.2 Perturbation Stress Testing (`N = 600` test subset, Accuracy / Urgent CNV Recall)
| Stress Condition | `baseline_inception_v3` | `baseline_xception` | `proposed_xception_cbam_clinical` |
| :--- | :---: | :---: | :---: |
| **Clean Baseline** | `97.50%` / `91.89%` | `97.00%` / `91.89%` | **`97.67%`** / **`93.24%`** |
| **High Contrast (`+20%`)** | `97.50%` / `91.89%` | `97.17%` / `91.89%` | **`97.67%`** / **`93.24%`** |
| **Low Contrast (`-20%`)** | **`97.50%`** / `91.89%` | `96.83%` / `91.89%` | **`97.50%`** / `91.89%` |
| **Scan Tilt (`+10°`)** | `97.33%` / `91.89%` | `97.00%` / `91.89%` | **`98.17%`** / **`93.24%`** |
| **Scan Tilt (`-10°`)** | **`97.67%`** / `91.89%` | `97.50%` / **`93.24%`** | **`97.67%`** / **`93.24%`** |
| **Low-Res Telemedicine (`112×112`)** | `69.17%` / `83.78%` | **`95.50%`** / `91.89%` | `90.50%` / `91.89%` |
| **Speckle Noise ($\sigma = 0.03$)** | **`33.83%`** / `91.89%` | `15.33%` / `21.62%` | `14.33%` / `100.00%` |
| **Speckle Noise ($\sigma = 0.08$)** | `12.50%` / `0.00%` | `12.50%` / `0.00%` | `12.33%` / `100.00%` |

- **Critical Insight:** Depthwise-separable Xception models preserve `90.50%–95.50%` accuracy under `112×112` telemedicine compression (vs. `69.17%` for InceptionV3), **while** all 3 models collapse under additive Gaussian noise (`12.33%–33.83%`), exposing a clinically vital out-of-distribution failure mode for future noise-augmented training or despeckling preprocessing.

---

## 9. Edge Performance, Latency & VRAM Profiling (`GTX 1650`)

| System / Model | Parameters | Mean Latency (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (FPS) | VRAM Footprint (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CXR DenseNet-121** | `6,949,634` | `22.59 ± 4.26` | `21.65` | `33.86` | `38.65` | `44.3` | `41.38` alloc / `220.00` res |
| **OCT `InceptionV3`** | `21,801,960` | `34.92 ± 1.38` | `34.64` | `36.00` | `41.73` | `28.6` | `194.50` peak alloc |
| **OCT `Xception`** | `20,823,344` | `16.79 ± 0.55` | **`16.64`** | **`17.74`** | **`18.57`** | **`59.6`** | **`190.03`** peak alloc |
| **OCT `Xception-CBAM`** | `21,347,730` | `18.20 ± 2.77` | `17.28` | `22.06` | `32.17` | `54.9` | `193.38` peak alloc |

---

## 10. Automated Verification, Compliance Tests & End-to-End Validation

1. **OCT Pipeline Unit Tests (`retinal_oct_project/tests/test_pipeline.py`):**
   - Verifies YAML/dataclass config loading, forward & Grad-CAM shapes (`(224, 224)`) across all 4 backbones, CutMix/MixUp soft-label conservation, `ClinicalCostSensitiveLoss` finite gradients, TemperatureScaler fitting, and clinical triage / penalty calculations → **`ALL UNIT TESTS PASSED`**.
2. **OCT Industry Compliance Tests (`retinal_oct_project/tests/test_industry_compliance.py`):**
   - Verifies boundary inputs (`all_black`, `all_white`, `64×64` tiny grayscale), finite outputs, bitwise inference determinism, and uncertainty escalation flagging on ambiguous borderline cases (`DRUSEN=0.45`, `CNV=0.40`) → **`ALL INDUSTRY COMPLIANCE TESTS PASSED`**.
3. **End-to-End Ensemble + Multi-XAI Smoke Test:**
   - Executed on a real `CNV` test scan using `baseline_inception_v3` + `proposed_xception_cbam_clinical` + Temperature Scaling + `OCTGradCAM` + `compute_occlusion_sensitivity` + `compute_lime_explanation` + `evaluate_clinical_triage` → **`E2E_OK: CNV Urgent 0.9871 (224, 224) (224, 224) (224, 224, 3)`**.
4. **CXR Suites (`pneumonia_xray_project/test_suite.py` & `industry_standard_tests.py`):**
   - Covers patient leakage audit, clinical binary metrics, 8 perturbation checks, latency profiling, Grad-CAM sanity, and extreme saturation boundaries (`zeros`, `+1024`, `-1024`, uniform noise).

---

## 11. Complete Repository & Artifact Directory Map

```text
c:\Users\Taaru\OneDrive\Desktop\MIT\
├── MASTER_PROJECT_DOSSIER_LUNG_AND_RETINA.md   # This complete A-to-Z document
├── MAHE DATASET/
│   ├── chest_xray/                             # 5,856 binary CXR images
│   ├── chest_xray_3class/                      # 5,856 3-class CXR images
│   └── retinal_oct_c8/
│       ├── raw/                                # Original 24,000 Kaggle OCT-C8 images
│       └── clean/images_224/                   # 23,839 deduplicated 224x224 lossless PNGs
├── pneumonia_xray_project/
│   ├── models/
│   │   ├── fine_tuned_pneumonia.pt
│   │   └── fine_tuned_3class_pneumonia.pt
│   ├── src/
│   │   ├── app.py                              # Unified Multi-Modal Streamlit UI (CXR + OCT)
│   │   ├── utils.py, train.py, train_3class.py
│   │   ├── evaluate.py, evaluate_3class.py, inference.py
│   │   ├── gradcam.py, staging.py              # 6-Zone Brixia CXR severity engine
│   │   └── reorganize_dataset.py
│   ├── test_reports/                           # CXR confusion matrix, ROC/PR, stress, latency, XAI PNGs
│   ├── industry_standard_tests.py, test_suite.py
│   ├── FINAL_TESTING_PRESENTATION_REPORT.md
│   └── PROJECT_REPORT.md, System_Design_Document.pdf
└── retinal_oct_project/
    ├── configs/default.yaml                    # Central hyperparameters, paths & triage matrix
    ├── docs/ARCHITECTURE_SPEC.md               # Software & publication specification
    ├── models/
    │   ├── baseline_inception_v3.pt (+ _calibration.json)
    │   ├── baseline_xception.pt (+ _calibration.json)
    │   └── proposed_xception_cbam_clinical.pt (+ _calibration.json)
    ├── reports/
    │   ├── dataset_audit_report.json, dataset_manifest_raw.json
    │   ├── clean_dataset_audit.json, clean_splits.csv, clean_splits_224.csv
    │   ├── conference_comparison_table.csv, conference_comparison_table.md
    │   ├── CONFERENCE_RESULTS_SUMMARY.md
    │   ├── *_history.json
    │   └── {baseline_inception_v3, baseline_xception, proposed_xception_cbam_clinical, proposed_calibrated_ensemble}/
    │       ├── *_benchmark_report.json
    │       ├── *_confusion_matrix.png, *_roc_curves.png, *_pr_curves.png, *_reliability.png
    │       └── xai_{AMD,CNV,CSR}.png
    ├── src/
    │   ├── core/{config.py, reproducibility.py}
    │   ├── data/{audit_dataset.py, clean_and_split.py, prepare_224_cache.py, dataset.py}
    │   ├── models/{attention.py, factory.py}
    │   ├── training/{augmentations.py, losses.py, trainer.py}
    │   ├── calibration/{temperature_scaling.py, calibrate_checkpoint.py}
    │   ├── triage/clinical_triage.py
    │   ├── xai/{gradcam.py, occlusion.py, lime_explainer.py, faithfulness.py}
    │   ├── evaluation/{metrics.py, stress_test.py, profiler.py, benchmark.py, ensemble_benchmark.py, compare_models.py, generate_paper_summary.py}
    │   └── ui/oct_dashboard.py
    └── tests/{test_pipeline.py, test_industry_compliance.py}
```

---

## 12. How to Run Everything (CLI, Training, Benchmarking & Web UI)

### Launch Web Dashboard
```powershell
# Unified Multi-Modal Platform (Chest X-Ray + Retinal OCT)
streamlit run c:\Users\Taaru\OneDrive\Desktop\MIT\pneumonia_xray_project\src\app.py

# Standalone Retinal OCT Dashboard
streamlit run c:\Users\Taaru\OneDrive\Desktop\MIT\retinal_oct_project\src\ui\oct_dashboard.py
```

### Reproduce Retinal OCT Pipeline End-to-End
```powershell
$env:PYTHONPATH="c:\Users\Taaru\OneDrive\Desktop\MIT\retinal_oct_project"

# 1. Data Audit, Cleaning & 224x224 Cache
python -m src.data.audit_dataset
python -m src.data.clean_and_split
python -m src.data.prepare_224_cache

# 2. Train & Calibrate Models
python -m src.training.trainer --model inception_v3 --run-name baseline_inception_v3 --aug-mode both --no-cost-sensitive --epochs 10 --patience 4
python -m src.training.trainer --model xception --run-name baseline_xception --aug-mode both --no-cost-sensitive --epochs 6 --patience 4
python -m src.training.trainer --model xception_cbam --run-name proposed_xception_cbam_clinical --aug-mode both --epochs 6 --patience 4

# 3. Benchmark, Ensemble & Summary Tables
python -m src.evaluation.benchmark --run-name baseline_inception_v3
python -m src.evaluation.benchmark --run-name baseline_xception --baseline-run baseline_inception_v3
python -m src.evaluation.benchmark --run-name proposed_xception_cbam_clinical --baseline-run baseline_xception
python -m src.evaluation.ensemble_benchmark
python -m src.evaluation.generate_paper_summary

# 4. Run Verification Tests
python c:\Users\Taaru\OneDrive\Desktop\MIT\retinal_oct_project\tests\test_pipeline.py
python c:\Users\Taaru\OneDrive\Desktop\MIT\retinal_oct_project\tests\test_industry_compliance.py
```

### Reproduce Chest X-Ray Pipeline
```powershell
cd c:\Users\Taaru\OneDrive\Desktop\MIT\pneumonia_xray_project
python src/inference.py
python industry_standard_tests.py
python test_suite.py
```

---

## 13. Conference Paper Writing Blueprint (Ready-to-Draft Guide)

1. **Recommended Paper Framing (Two Options for Your Friend):**
   - **Option A (Ophthalmic Focus):** *"Clinically Calibrated and Uncertainty-Aware Retinal OCT Triage via Attention-Enhanced Ensembling and Forensic Leakage Elimination"*
   - **Option B (Unified Multi-Organ Focus):** *"A Unified Multi-Organ (CXR & Retinal OCT) Explainable Clinical Triage Architecture with Post-Hoc Calibration and Perturbation Stress Validation"*
2. **Suggested IEEE 2-Column Section Map (6 Pages):**
   - **I. Introduction:** Clinical burden of delayed CXR/OCT triage, limitations of black-box CNNs, and **4 explicit contributions** (Leakage/Collision Audit, CBAM + Cost-Sensitive + Calibrated Ensemble, Clinical Triage & Zero Urgent-Misses, Quantitative XAI + Stress Vulnerability Discovery).
   - **II. Related Work:** Contrast Noor et al. (2025), De Fauw et al. (2018), Borghesi & Maroldi (2020), and Woo et al. (2018) in a structured gap matrix.
   - **III. Methodology:** Forensic data hygiene (`24,000 → 23,839`), architectures (`DenseNet-121` + Brixia for CXR; `InceptionV3` + `Xception-CBAM` + `CutMix/MixUp` + Temperature Scaling + 4-Tier Triage for OCT).
   - **IV. Experimental Setup & Hardware Optimization:** GTX 1650 (4 GB VRAM) profiling, FP32 vs. FP16 TU117 discovery (`2.8×` speedup), deterministic seeding (`seed=42`).
   - **V. Results & Discussion:** Use generated figures in `retinal_oct_project/reports/` and `pneumonia_xray_project/test_reports/` (Confusion matrices, ROC/PR curves, Reliability diagrams, XAI Deletion/Insertion AUC, and the 8-condition perturbation stress table highlighting Gaussian speckle sensitivity).
   - **VI. Conclusion & Future Work:** Highlight noise-augmented / despeckling training to fix the $\sigma=0.03$ speckle vulnerability and prospective multi-center external validation.

# Multi-Modal Clinical AI Diagnostic, Triage & Explainability Platform

A unified, pure-PyTorch clinical imaging AI platform covering **Pulmonary Chest X-Ray (Pneumonia & 6-Zone Brixia Staging)** and **Ophthalmic Retinal OCT (8-Class Disease Classification, Temperature Calibration, 4-Tier Triage & Quantitative XAI)**.

## Modules
- **[pneumonia_xray_project/](pneumonia_xray_project/)** — DenseNet-121 (`torchxrayvision`) Chest X-Ray classification (Binary + 3-Class Bacterial/Viral/Normal), 6-Zone Brixia Radiographic Severity Scoring (`RSS 0–18`), Grad-CAM, and unified Streamlit UI (`src/app.py`).
- **[retinal_oct_project/](retinal_oct_project/)** — Leakage-free `Retinal OCT-C8` pipeline (`23,839` unique scans), `InceptionV3` + `Xception` + residual `XceptionCBAM` + `Calibrated Ensemble` (`97.50%` accuracy, `0.9989` ROC-AUC, `0.0082` ECE, `0` Urgent→Observation misses), `CutMix`/`MixUp`, Clinical Cost-Sensitive Loss, `Grad-CAM` + `Occlusion Sensitivity` + `LIME`, and Deletion/Insertion faithfulness.
- **[MASTER_PROJECT_DOSSIER_LUNG_AND_RETINA.md](MASTER_PROJECT_DOSSIER_LUNG_AND_RETINA.md)** — Complete A-to-Z technical, mathematical, dataset, experimental, and conference-paper reference document covering both organs.

## Quick Launch
```powershell
pip install -r retinal_oct_project/requirements.txt
pip install -r pneumonia_xray_project/requirements.txt
streamlit run pneumonia_xray_project/src/app.py
```

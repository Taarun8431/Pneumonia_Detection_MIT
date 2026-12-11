# RetinalVision-Calibrated: Explainable & Clinically Triage-Aware Retinal OCT Classification

A conference-grade, modular PyTorch platform for **8-class Retinal OCT disease classification** (`AMD`, `CNV`, `CSR`, `DME`, `DR`, `DRUSEN`, `MH`, `NORMAL`), post-hoc **Temperature Scaling calibration**, **4-tier clinical referral triage**, **quantitative XAI faithfulness** (Grad-CAM, Occlusion Sensitivity, LIME), and **FDA SaMD / ISO-IEC 25010 / GMLP** validation.

## Documentation
- Full system design, research gap matrix, and experimental protocol: [docs/ARCHITECTURE_SPEC.md](docs/ARCHITECTURE_SPEC.md)

## Quick Workflow
1. **Audit & Clean Dataset:** `python -m src.data.audit_dataset` → `python -m src.data.clean_and_split`
2. **Train Models & Ablations:** `python -m src.training.trainer --model xception_cbam`
3. **Calibrate & Evaluate:** `python -m src.calibration.temperature_scaling` → `python -m src.evaluation.benchmark`
4. **Launch Clinical UI:** `streamlit run src/ui/oct_dashboard.py`

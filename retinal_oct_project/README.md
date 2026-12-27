# RetinalVision-Calibrated: Explainable & Clinically Triage-Aware Retinal OCT Classification

A turnkey, modular pure-PyTorch platform for **8-class Retinal OCT disease classification** (`AMD`, `CNV`, `CSR`, `DME`, `DR`, `DRUSEN`, `MH`, `NORMAL`), post-hoc **Temperature Scaling calibration**, **4-tier clinical referral triage**, **quantitative XAI faithfulness** (Grad-CAM, Occlusion Sensitivity, LIME with Deletion/Insertion AUC), and **FDA SaMD / ISO-IEC 25010 / GMLP** validation.

> **No Training Required:** All 3 trained OCT checkpoints (`baseline_inception_v3.pt`, `baseline_xception.pt`, `proposed_xception_cbam_clinical.pt`) and their `_calibration.json` parameters are bundled directly under `models/`.

## Quick Start (Pre-Trained Inference & Triage UI)

```powershell
# From retinal_oct_project/
pip install -r requirements.txt
streamlit run src/ui/oct_dashboard.py

# Verify unit, compliance & deployment tests
python tests/test_pipeline.py
python tests/test_industry_compliance.py
python tests/test_dashboard_deployment.py
```

## Key Benchmark Results (`N = 2,797` Deduplicated Test Set)

| Model / Run | Accuracy (%) [95% CI] | Macro-F1 | ROC-AUC | CNV Recall (%) | ECE (Pre → Post) | Avg Clinical Penalty | P50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_inception_v3` | `97.25` `[96.60, 97.82]` | `0.9724` | `0.9981` | `93.43` | `0.0469 → 0.0081` | `0.206` | `34.64 ms` |
| `baseline_xception` | `97.21` `[96.57, 97.78]` | `0.9721` | `0.9979` | `92.29` | `0.0410 → 0.0097` | `0.226` | `16.64 ms` |
| `proposed_xception_cbam_clinical` | `97.32` `[96.71, 97.85]` | `0.9731` | `0.9983` | `92.57` | `0.0500 → 0.0080` | `0.256` | `17.46 ms` |
| **`proposed_calibrated_ensemble`** | **`97.50`** `[96.89, 98.07]` | **`0.9749`** | **`0.9989`** | **`93.43`** | **`0.0082`** | **`0.192`** | — |

- **Forensic Dataset Hygiene:** Audited `24,000` raw Retinal OCT-C8 images, removing `14` cross-class label collisions and `147` duplicate copies (`48` cross-split leaks) to yield `23,839` strictly unique scans.
- **Clinical Safety:** The calibrated dual-backbone ensemble (`InceptionV3 + Xception-CBAM`) achieved **0 catastrophic `Urgent (CNV) → Observation (NORMAL)` misses (`0 / 350`)**.

## Documentation
- System architecture, mathematical design & experimental protocol: [docs/ARCHITECTURE_SPEC.md](docs/ARCHITECTURE_SPEC.md)
- Detailed benchmark results & stress tests: [reports/CONFERENCE_RESULTS_SUMMARY.md](reports/CONFERENCE_RESULTS_SUMMARY.md)

## Optional: Reproduce Training & Benchmarking from Raw Dataset
```powershell
$env:PYTHONPATH="."

# 1. Audit, clean & cache dataset
python -m src.data.audit_dataset
python -m src.data.clean_and_split
python -m src.data.prepare_224_cache

# 2. Train & calibrate models
python -m src.training.trainer --model inception_v3 --run-name baseline_inception_v3 --aug-mode both --no-cost-sensitive --epochs 10 --patience 4
python -m src.training.trainer --model xception --run-name baseline_xception --aug-mode both --no-cost-sensitive --epochs 6 --patience 4
python -m src.training.trainer --model xception_cbam --run-name proposed_xception_cbam_clinical --aug-mode both --epochs 6 --patience 4

# 3. Benchmark & ensemble summary
python -m src.evaluation.benchmark --run-name proposed_xception_cbam_clinical --baseline-run baseline_xception
python -m src.evaluation.ensemble_benchmark
```

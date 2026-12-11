# RetinalVision-Calibrated: Conference Benchmark & Verification Report

## 1. Forensic Dataset Audit & Leakage Elimination
- **Raw Dataset:** 24000 images (Modes: {'RGB': 12000, 'L': 12000})
- **Detected Cross-Split Exact Leaks:** 48 groups
- **Detected Label Collisions:** 14 conflicting images removed
- **Removed Duplicate Copies:** 147
- **Final Leakage-Free Total:** 23839 unique scans (`{'test': 2797, 'train': 18250, 'val': 2792}`)

## 2. Main Model & Ablation Comparison
| Run | Accuracy (%) [95% CI] | Macro-F1 | ROC-AUC | CNV Recall (%) | DRUSEN F1 | ECE (Pre→Post) | Avg Clinical Penalty | P50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_inception_v3` | **97.25** [96.60, 97.82] | 0.9724 | 0.9981 | 93.43 | 0.9353 | 0.0469 → 0.0081 | 0.206 | 34.64 |
| `baseline_xception` | **97.21** [96.57, 97.78] | 0.9721 | 0.9979 | 92.29 | 0.9286 | 0.0410 → 0.0097 | 0.226 | 16.64 |
| `proposed_calibrated_ensemble` | **97.50** [96.89, 98.07] | 0.9749 | 0.9989 | 93.43 | 0.9341 | 0.0082 → 0.0082 | 0.192 | 0.00 |
| `proposed_xception_cbam_clinical` | **97.32** [96.71, 97.85] | 0.9731 | 0.9983 | 92.57 | 0.9345 | 0.0500 → 0.0080 | 0.256 | 17.46 |

### Detailed Diagnostics: `baseline_inception_v3`
- **Optimal Temperature ($T$):** `0.6968`
- **ECE:** `0.0469` → `0.0081` | **Brier:** `0.0442`
- **Clinical Penalty Score:** Total=`575`, Avg/Scan=`0.206`
- **XAI Faithfulness (N=24):** Grad-CAM Insertion AUC=`0.7658`, Deletion AUC=`0.3320` | Occlusion Insertion AUC=`0.6501`
- **Perturbation Stress Robustness:**
  - Clean Baseline: Acc=`97.50%`, CNV Recall=`91.89%`
  - Speckle Noise (Low sigma=0.03): Acc=`33.83%`, CNV Recall=`91.89%`
  - Speckle Noise (Med sigma=0.08): Acc=`12.50%`, CNV Recall=`0.00%`
  - High Contrast (+20%): Acc=`97.50%`, CNV Recall=`91.89%`
  - Low Contrast (-20%): Acc=`97.50%`, CNV Recall=`91.89%`
  - Scan Tilt (+10 deg): Acc=`97.33%`, CNV Recall=`91.89%`
  - Scan Tilt (-10 deg): Acc=`97.67%`, CNV Recall=`91.89%`
  - Low-Res Telemedicine (112x112): Acc=`69.17%`, CNV Recall=`83.78%`

### Detailed Diagnostics: `baseline_xception`
- **Optimal Temperature ($T$):** `0.7282`
- **ECE:** `0.0410` → `0.0097` | **Brier:** `0.0441`
- **Clinical Penalty Score:** Total=`633`, Avg/Scan=`0.226`
- **McNemar vs Baseline:** `p = 1.0000e+00` (Significant at α=0.05: `False`)
- **XAI Faithfulness (N=24):** Grad-CAM Insertion AUC=`0.7531`, Deletion AUC=`0.4339` | Occlusion Insertion AUC=`0.6875`
- **Perturbation Stress Robustness:**
  - Clean Baseline: Acc=`97.00%`, CNV Recall=`91.89%`
  - Speckle Noise (Low sigma=0.03): Acc=`15.33%`, CNV Recall=`21.62%`
  - Speckle Noise (Med sigma=0.08): Acc=`12.50%`, CNV Recall=`0.00%`
  - High Contrast (+20%): Acc=`97.17%`, CNV Recall=`91.89%`
  - Low Contrast (-20%): Acc=`96.83%`, CNV Recall=`91.89%`
  - Scan Tilt (+10 deg): Acc=`97.00%`, CNV Recall=`91.89%`
  - Scan Tilt (-10 deg): Acc=`97.50%`, CNV Recall=`93.24%`
  - Low-Res Telemedicine (112x112): Acc=`95.50%`, CNV Recall=`91.89%`

### Detailed Diagnostics: `proposed_calibrated_ensemble`
- **Optimal Temperature ($T$):** `0.7025`
- **ECE:** `0.0082` → `0.0082` | **Brier:** `0.0387`
- **Clinical Penalty Score:** Total=`536`, Avg/Scan=`0.192`
- **McNemar vs Baseline:** `p = 3.0200e-01` (Significant at α=0.05: `False`)

### Detailed Diagnostics: `proposed_xception_cbam_clinical`
- **Optimal Temperature ($T$):** `0.7082`
- **ECE:** `0.0500` → `0.0080` | **Brier:** `0.0420`
- **Clinical Penalty Score:** Total=`715`, Avg/Scan=`0.256`
- **McNemar vs Baseline:** `p = 7.6079e-01` (Significant at α=0.05: `False`)
- **XAI Faithfulness (N=24):** Grad-CAM Insertion AUC=`0.7361`, Deletion AUC=`0.4440` | Occlusion Insertion AUC=`0.6155`
- **Perturbation Stress Robustness:**
  - Clean Baseline: Acc=`97.67%`, CNV Recall=`93.24%`
  - Speckle Noise (Low sigma=0.03): Acc=`14.33%`, CNV Recall=`100.00%`
  - Speckle Noise (Med sigma=0.08): Acc=`12.33%`, CNV Recall=`100.00%`
  - High Contrast (+20%): Acc=`97.67%`, CNV Recall=`93.24%`
  - Low Contrast (-20%): Acc=`97.50%`, CNV Recall=`91.89%`
  - Scan Tilt (+10 deg): Acc=`98.17%`, CNV Recall=`93.24%`
  - Scan Tilt (-10 deg): Acc=`97.67%`, CNV Recall=`93.24%`
  - Low-Res Telemedicine (112x112): Acc=`90.50%`, CNV Recall=`91.89%`

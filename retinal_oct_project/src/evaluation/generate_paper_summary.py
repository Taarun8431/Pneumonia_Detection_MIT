"""Compile all experimental, calibration, stress, XAI, and profiling JSONs into a publication report."""

import json
from pathlib import Path
from typing import List

from src.core.config import load_config
from src.evaluation.compare_models import build_comparison_tables


def generate_conference_summary(reports_dir: Path, run_names: List[str] | None = None) -> Path:
    rows = build_comparison_tables(reports_dir, run_names=run_names)
    audit_path = reports_dir / "dataset_audit_report.json"
    clean_path = reports_dir / "clean_dataset_audit.json"

    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
    clean = json.loads(clean_path.read_text(encoding="utf-8")) if clean_path.exists() else {}

    lines = [
        "# RetinalVision-Calibrated: Conference Benchmark & Verification Report",
        "",
        "## 1. Forensic Dataset Audit & Leakage Elimination",
        f"- **Raw Dataset:** {audit.get('total_valid_images', 'N/A')} images (Modes: {audit.get('image_modes', {})})",
        f"- **Detected Cross-Split Exact Leaks:** {audit.get('duplicate_audit', {}).get('cross_split_byte_leak_groups', 'N/A')} groups",
        f"- **Detected Label Collisions:** {clean.get('dropped_label_conflict_images', 'N/A')} conflicting images removed",
        f"- **Removed Duplicate Copies:** {clean.get('dropped_duplicate_copies', 'N/A')}",
        f"- **Final Leakage-Free Total:** {clean.get('clean_total', 'N/A')} unique scans (`{clean.get('clean_split_totals', {})}`)",
        "",
        "## 2. Main Model & Ablation Comparison",
    ]

    md_table = reports_dir / "conference_comparison_table.md"
    if md_table.exists():
        lines.append(md_table.read_text(encoding="utf-8"))

    for r in rows:
        rn = r["run_name"]
        rep_path = reports_dir / rn / f"{rn}_benchmark_report.json"
        if not rep_path.exists():
            continue
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        lines.append(f"### Detailed Diagnostics: `{rn}`")
        lines.append(f"- **Optimal Temperature ($T$):** `{rep['temperature']:.4f}`")
        lines.append(
            f"- **ECE:** `{rep['calibration_before']['ece']:.4f}` → `{rep['calibration_after']['ece']:.4f}` | "
            f"**Brier:** `{rep['calibration_after']['brier_score']:.4f}`"
        )
        lines.append(
            f"- **Clinical Penalty Score:** Total=`{rep['clinical_penalty']['total_penalty_points']}`, "
            f"Avg/Scan=`{rep['clinical_penalty']['average_penalty_per_scan']:.3f}`"
        )
        if rep.get("mcnemar_vs_baseline"):
            mc = rep["mcnemar_vs_baseline"]
            lines.append(
                f"- **McNemar vs Baseline:** `p = {mc['p_value']:.4e}` "
                f"(Significant at α=0.05: `{mc['significant_at_0_05']}`)"
            )
        if rep.get("xai_faithfulness"):
            xf = rep["xai_faithfulness"]
            lines.append(
                f"- **XAI Faithfulness (N={xf['samples_evaluated']}):** "
                f"Grad-CAM Insertion AUC=`{xf['gradcam_mean_insertion_auc']:.4f}`, "
                f"Deletion AUC=`{xf['gradcam_mean_deletion_auc']:.4f}` | "
                f"Occlusion Insertion AUC=`{xf['occlusion_mean_insertion_auc']:.4f}`"
            )
        if rep.get("stress_test"):
            lines.append("- **Perturbation Stress Robustness:**")
            for cond, vals in rep["stress_test"].items():
                lines.append(
                    f"  - {cond}: Acc=`{vals['accuracy']*100:.2f}%`, "
                    f"CNV Recall=`{vals['cnv_urgent_recall']*100:.2f}%`"
                )
        lines.append("")

    out_path = reports_dir / "CONFERENCE_RESULTS_SUMMARY.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    cfg = load_config()
    out = generate_conference_summary(cfg.paths.reports_dir)
    print(f"Generated {out}")

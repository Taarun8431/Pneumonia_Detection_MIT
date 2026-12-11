"""Aggregate benchmark reports into conference-ready comparison tables (Markdown, CSV, LaTeX)."""

import csv
import json
from pathlib import Path
from typing import Dict, List

from src.core.config import load_config


def build_comparison_tables(reports_dir: Path, run_names: List[str] | None = None) -> List[Dict]:
    """Collect *_benchmark_report.json files and produce Markdown, CSV, and LaTeX tables."""
    rows: List[Dict] = []

    if run_names:
        report_files = [reports_dir / rn / f"{rn}_benchmark_report.json" for rn in run_names]
        report_files = [p for p in report_files if p.exists()]
    else:
        report_files = sorted(reports_dir.glob("*/*_benchmark_report.json"))

    for rf in report_files:
        with open(rf, "r", encoding="utf-8") as f:
            rep = json.load(f)
        m = rep["metrics"]
        cnv_rec = m["per_class"]["CNV"]["recall_sensitivity"]
        drusen_f1 = m["per_class"]["DRUSEN"]["f1_score"]
        rows.append({
            "run_name": rep["run_name"],
            "model_name": rep["model_name"],
            "accuracy_pct": round(m["accuracy"] * 100.0, 2),
            "acc_95ci": f"[{rep['accuracy_with_95ci']['ci_low']*100:.2f}, {rep['accuracy_with_95ci']['ci_high']*100:.2f}]",
            "macro_f1": round(m["macro_f1"], 4),
            "macro_roc_auc": round(m["macro_roc_auc_ovr"], 4),
            "cnv_recall_pct": round(cnv_rec * 100.0, 2),
            "drusen_f1": round(drusen_f1, 4),
            "ece_before": round(rep["calibration_before"]["ece"], 4),
            "ece_after": round(rep["calibration_after"]["ece"], 4),
            "brier_after": round(rep["calibration_after"]["brier_score"], 4),
            "avg_penalty": round(rep["clinical_penalty"]["average_penalty_per_scan"], 3),
            "p50_ms": round(rep["profiler"]["p50_latency_ms"], 2),
            "peak_vram_mb": round(rep["profiler"]["peak_vram_mb"], 1),
        })

    if not rows:
        return rows

    csv_out = reports_dir / "conference_comparison_table.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "| Run | Accuracy (%) [95% CI] | Macro-F1 | ROC-AUC | CNV Recall (%) | DRUSEN F1 | ECE (Pre→Post) | Avg Clinical Penalty | P50 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['run_name']}` | **{r['accuracy_pct']:.2f}** {r['acc_95ci']} | {r['macro_f1']:.4f} | "
            f"{r['macro_roc_auc']:.4f} | {r['cnv_recall_pct']:.2f} | {r['drusen_f1']:.4f} | "
            f"{r['ece_before']:.4f} → {r['ece_after']:.4f} | {r['avg_penalty']:.3f} | {r['p50_ms']:.2f} |"
        )
    (reports_dir / "conference_comparison_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return rows


if __name__ == "__main__":
    cfg = load_config()
    table_rows = build_comparison_tables(cfg.paths.reports_dir)
    print(json.dumps(table_rows, indent=2))

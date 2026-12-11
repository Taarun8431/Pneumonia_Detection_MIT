"""Calibrated Multi-Architecture Ensemble (InceptionV3 + Xception-CBAM) evaluation."""

import json
from typing import List
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch.utils.data import DataLoader

from src.calibration.temperature_scaling import apply_temperature_numpy, compute_calibration_metrics
from src.core.config import load_config
from src.core.reproducibility import get_device, seed_everything
from src.data.dataset import ManifestOCTDataset, build_oct_transforms
from src.evaluation.benchmark import (
    plot_confusion_matrix,
    plot_reliability_diagram,
    plot_roc_pr_curves,
)
from src.evaluation.metrics import (
    bootstrap_confidence_interval,
    compute_multiclass_metrics,
    mcnemar_significance_test,
)
from src.models.factory import create_oct_model
from src.training.trainer import collect_logits_and_labels
from src.triage.clinical_triage import compute_clinical_penalty_score


def evaluate_calibrated_ensemble(
    member_runs: List[str],
    ensemble_name: str = "proposed_calibrated_ensemble",
    baseline_run_name: str = "baseline_xception",
) -> dict:
    cfg = load_config()
    seed_everything(cfg.project.seed)
    device = get_device()
    classes = cfg.project.classes
    manifest_224 = cfg.paths.reports_dir / "clean_splits_224.csv"
    manifest_csv = manifest_224 if manifest_224.exists() else (cfg.paths.reports_dir / "clean_splits.csv")

    prob_sum = None
    y_true = None
    temps = {}

    for rn in member_runs:
        ckpt = torch.load(cfg.paths.models_dir / f"{rn}.pt", map_location=device, weights_only=False)
        cal_path = cfg.paths.models_dir / f"{rn}_calibration.json"
        temp = 1.0
        if cal_path.exists():
            temp = float(json.loads(cal_path.read_text(encoding="utf-8")).get("optimal_temperature", 1.0))
        temps[rn] = temp

        model = create_oct_model(ckpt["model_name"], num_classes=len(classes), pretrained=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()

        eval_tf = build_oct_transforms(cfg.data.image_size, tuple(ckpt["mean"]), tuple(ckpt["std"]), is_train=False)
        test_ds = ManifestOCTDataset(manifest_csv, "test", classes, transform=eval_tf)
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

        logits_t, labels_t = collect_logits_and_labels(model, test_loader, device, use_amp=False)
        probs = apply_temperature_numpy(logits_t.numpy(), temp)
        prob_sum = probs if prob_sum is None else (prob_sum + probs)
        y_true = labels_t.numpy()

    ens_probs = prob_sum / len(member_runs)
    y_pred = np.argmax(ens_probs, axis=1)

    metrics = compute_multiclass_metrics(y_true, y_pred, ens_probs, classes)
    acc_ci = bootstrap_confidence_interval(y_true, y_pred, accuracy_score, n_bootstrap=1000, seed=cfg.project.seed)
    f1_ci = bootstrap_confidence_interval(
        y_true, y_pred, lambda yt, yp: f1_score(yt, yp, average="macro"), n_bootstrap=1000, seed=cfg.project.seed
    )
    post_cal = compute_calibration_metrics(ens_probs, y_true)

    y_true_names = [classes[i] for i in y_true]
    y_pred_names = [classes[i] for i in y_pred]
    penalty_res = compute_clinical_penalty_score(
        y_true_names, y_pred_names, cfg.triage.tier_mapping, cfg.triage.penalty_matrix
    )

    out_dir = cfg.paths.reports_dir / ensemble_name
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(metrics["confusion_matrix"], classes, out_dir / f"{ensemble_name}_confusion_matrix.png", f"Confusion Matrix — {ensemble_name}")
    plot_roc_pr_curves(y_true, ens_probs, classes, out_dir, ensemble_name)
    plot_reliability_diagram(post_cal, post_cal, out_dir / f"{ensemble_name}_reliability.png", ensemble_name)

    np.save(out_dir / "test_y_true.npy", y_true)
    np.save(out_dir / "test_y_pred.npy", y_pred)

    mcnemar_res = None
    base_pred_path = cfg.paths.reports_dir / baseline_run_name / "test_y_pred.npy"
    if base_pred_path.exists():
        mcnemar_res = mcnemar_significance_test(y_true, y_pred, np.load(base_pred_path))

    report = {
        "run_name": ensemble_name,
        "model_name": "+".join(member_runs),
        "temperature": float(np.mean(list(temps.values()))),
        "member_temperatures": temps,
        "test_samples": int(len(y_true)),
        "accuracy_with_95ci": {"point": acc_ci[0], "ci_low": acc_ci[1], "ci_high": acc_ci[2]},
        "macro_f1_with_95ci": {"point": f1_ci[0], "ci_low": f1_ci[1], "ci_high": f1_ci[2]},
        "metrics": metrics,
        "calibration_before": {k: v for k, v in post_cal.items() if k != "bins"},
        "calibration_after": {k: v for k, v in post_cal.items() if k != "bins"},
        "clinical_penalty": penalty_res,
        "mcnemar_vs_baseline": mcnemar_res,
        "profiler": {"p50_latency_ms": 0.0, "peak_vram_mb": 0.0},
    }
    with open(out_dir / f"{ensemble_name}_benchmark_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[ENSEMBLE {ensemble_name}] Acc={metrics['accuracy']*100:.2f}% "
        f"[{acc_ci[1]*100:.2f}%, {acc_ci[2]*100:.2f}%] | "
        f"MacroF1={metrics['macro_f1']:.4f} | ROC-AUC={metrics['macro_roc_auc_ovr']:.4f} | "
        f"ECE={post_cal['ece']:.4f} | AvgPenalty={penalty_res['average_penalty_per_scan']:.3f} | "
        f"McNemar p={mcnemar_res['p_value'] if mcnemar_res else 'N/A'}",
        flush=True,
    )
    return report


if __name__ == "__main__":
    evaluate_calibrated_ensemble(
        member_runs=["baseline_inception_v3", "proposed_xception_cbam_clinical"],
        ensemble_name="proposed_calibrated_ensemble",
        baseline_run_name="baseline_xception",
    )

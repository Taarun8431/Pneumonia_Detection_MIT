"""Full conference-grade evaluation, calibration plots, XAI faithfulness, stress tests & profiling."""

import argparse
import json
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_recall_curve, roc_curve, auc
import torch
from torch.utils.data import DataLoader

from src.calibration.temperature_scaling import apply_temperature_numpy, compute_calibration_metrics
from src.core.config import load_config
from src.core.reproducibility import get_device, seed_everything
from src.data.dataset import ManifestOCTDataset, build_oct_transforms, load_oct_image_for_inference
from src.evaluation.metrics import (
    bootstrap_confidence_interval,
    compute_multiclass_metrics,
    mcnemar_significance_test,
)
from src.evaluation.profiler import profile_model_inference
from src.evaluation.stress_test import run_stress_evaluation
from src.models.factory import create_oct_model, get_gradcam_target_layer
from src.training.trainer import collect_logits_and_labels
from src.triage.clinical_triage import compute_clinical_penalty_score
from src.xai.faithfulness import compute_deletion_insertion_auc
from src.xai.gradcam import OCTGradCAM, overlay_heatmap
from src.xai.occlusion import compute_occlusion_sensitivity


def plot_confusion_matrix(cm: List[List[int]], classes: List[str], out_path: Path, title: str) -> None:
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_roc_pr_curves(y_true: np.ndarray, y_probs: np.ndarray, classes: List[str], out_dir: Path, run_name: str) -> None:
    y_oh = np.eye(len(classes))[y_true]

    plt.figure(figsize=(8, 6))
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_oh[:, i], y_probs[:, i])
        plt.plot(fpr, tpr, label=f"{cls} (AUC={auc(fpr, tpr):.4f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"One-vs-Rest ROC Curves — {run_name}")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / f"{run_name}_roc_curves.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 6))
    for i, cls in enumerate(classes):
        prec, rec, _ = precision_recall_curve(y_oh[:, i], y_probs[:, i])
        plt.plot(rec, prec, label=f"{cls} (AUC={auc(rec, prec):.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"One-vs-Rest Precision-Recall Curves — {run_name}")
    plt.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / f"{run_name}_pr_curves.png", dpi=200)
    plt.close()


def plot_reliability_diagram(raw_cal: Dict, post_cal: Dict, out_path: Path, run_name: str) -> None:
    plt.figure(figsize=(6.5, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")

    for label, cal_dict, marker in [
        (f"Uncalibrated (ECE={raw_cal['ece']:.4f})", raw_cal, "o-"),
        (f"Temp-Scaled (ECE={post_cal['ece']:.4f})", post_cal, "s-"),
    ]:
        xs = [b["confidence"] for b in cal_dict["bins"] if b["count"] > 0]
        ys = [b["accuracy"] for b in cal_dict["bins"] if b["count"] > 0]
        plt.plot(xs, ys, marker, label=label)

    plt.xlabel("Predicted Confidence")
    plt.ylabel("Empirical Accuracy")
    plt.title(f"Reliability Diagram — {run_name}")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def evaluate_checkpoint(
    run_name: str,
    baseline_run_name: str | None = None,
    run_stress: bool = True,
    run_xai_faithfulness: bool = True,
) -> Dict:
    cfg = load_config()
    seed_everything(cfg.project.seed)
    device = get_device()
    classes = cfg.project.classes

    ckpt_path = cfg.paths.models_dir / f"{run_name}.pt"
    cal_path = cfg.paths.models_dir / f"{run_name}_calibration.json"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    mean = tuple(ckpt["mean"])
    std = tuple(ckpt["std"])

    temperature = 1.0
    if cal_path.exists():
        with open(cal_path, "r", encoding="utf-8") as f:
            temperature = float(json.load(f).get("optimal_temperature", 1.0))

    model = create_oct_model(model_name, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    manifest_224 = cfg.paths.reports_dir / "clean_splits_224.csv"
    manifest_csv = manifest_224 if manifest_224.exists() else (cfg.paths.reports_dir / "clean_splits.csv")
    eval_tf = build_oct_transforms(cfg.data.image_size, mean, std, is_train=False)
    test_ds = ManifestOCTDataset(manifest_csv, "test", classes, transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=cfg.data.num_workers)

    logits_t, labels_t = collect_logits_and_labels(model, test_loader, device, use_amp=False)
    logits_np = logits_t.numpy()
    y_true = labels_t.numpy()

    raw_probs = apply_temperature_numpy(logits_np, 1.0)
    cal_probs = apply_temperature_numpy(logits_np, temperature)
    y_pred = np.argmax(cal_probs, axis=1)

    metrics = compute_multiclass_metrics(y_true, y_pred, cal_probs, classes)
    acc_ci = bootstrap_confidence_interval(y_true, y_pred, accuracy_score, n_bootstrap=1000, seed=cfg.project.seed)
    f1_ci = bootstrap_confidence_interval(
        y_true, y_pred, lambda yt, yp: f1_score(yt, yp, average="macro"), n_bootstrap=1000, seed=cfg.project.seed
    )

    raw_cal = compute_calibration_metrics(raw_probs, y_true)
    post_cal = compute_calibration_metrics(cal_probs, y_true)

    y_true_names = [classes[i] for i in y_true]
    y_pred_names = [classes[i] for i in y_pred]
    penalty_res = compute_clinical_penalty_score(
        y_true_names, y_pred_names, cfg.triage.tier_mapping, cfg.triage.penalty_matrix
    )

    out_dir = cfg.paths.reports_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(metrics["confusion_matrix"], classes, out_dir / f"{run_name}_confusion_matrix.png", f"Confusion Matrix — {run_name}")
    plot_roc_pr_curves(y_true, cal_probs, classes, out_dir, run_name)
    plot_reliability_diagram(raw_cal, post_cal, out_dir / f"{run_name}_reliability.png", run_name)

    # Save predictions for paired McNemar comparison
    np.save(out_dir / "test_y_true.npy", y_true)
    np.save(out_dir / "test_y_pred.npy", y_pred)

    mcnemar_res = None
    if baseline_run_name:
        base_pred_path = cfg.paths.reports_dir / baseline_run_name / "test_y_pred.npy"
        if base_pred_path.exists():
            base_pred = np.load(base_pred_path)
            mcnemar_res = mcnemar_significance_test(y_true, y_pred, base_pred)

    prof = profile_model_inference(model, input_shape=(1, 3, cfg.data.image_size, cfg.data.image_size), device=device)

    stress_res = None
    if run_stress:
        paths = [p for p, _ in test_ds.samples]
        lbls = [l for _, l in test_ds.samples]
        stress_res = run_stress_evaluation(
            model, paths, lbls, mean, std, image_size=cfg.data.image_size, device=device, max_samples=600
        )

    xai_res = None
    if run_xai_faithfulness:
        target_layer = get_gradcam_target_layer(model, model_name)
        del_aucs_cam, ins_aucs_cam = [], []
        del_aucs_occ, ins_aucs_occ = [], []

        # Sample up to 3 images per class (24 total) for quantitative XAI faithfulness + gallery
        gallery_samples = []
        per_cls_seen = {c: 0 for c in range(len(classes))}
        for p, lbl in test_ds.samples:
            if per_cls_seen[lbl] < 3:
                gallery_samples.append((p, lbl))
                per_cls_seen[lbl] += 1
            if len(gallery_samples) >= 24:
                break

        with OCTGradCAM(model, target_layer) as cam:
            for idx_g, (p, lbl) in enumerate(gallery_samples):
                t_img, rgb_img = load_oct_image_for_inference(p, cfg.data.image_size, mean, std)
                t_img = t_img.to(device)
                hm_cam = cam.generate(t_img, class_idx=lbl)
                hm_occ = compute_occlusion_sensitivity(model, t_img, class_idx=lbl, patch_size=28, stride=14)

                f_cam = compute_deletion_insertion_auc(model, t_img, hm_cam, class_idx=lbl, steps=15)
                f_occ = compute_deletion_insertion_auc(model, t_img, hm_occ, class_idx=lbl, steps=15)
                del_aucs_cam.append(f_cam["deletion_auc"])
                ins_aucs_cam.append(f_cam["insertion_auc"])
                del_aucs_occ.append(f_occ["deletion_auc"])
                ins_aucs_occ.append(f_occ["insertion_auc"])

                if idx_g < 8:
                    # Save sample XAI panel for first representative per class
                    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
                    axes[0].imshow(rgb_img)
                    axes[0].set_title(f"OCT ({classes[lbl]})")
                    axes[1].imshow(overlay_heatmap(rgb_img, hm_cam))
                    axes[1].set_title(f"Grad-CAM (Ins={f_cam['insertion_auc']:.2f})")
                    axes[2].imshow(overlay_heatmap(rgb_img, hm_occ))
                    axes[2].set_title(f"Occlusion (Ins={f_occ['insertion_auc']:.2f})")
                    for ax in axes:
                        ax.axis("off")
                    plt.tight_layout()
                    plt.savefig(out_dir / f"xai_{classes[lbl]}.png", dpi=160)
                    plt.close(fig)

        xai_res = {
            "samples_evaluated": len(gallery_samples),
            "gradcam_mean_deletion_auc": float(np.mean(del_aucs_cam)),
            "gradcam_mean_insertion_auc": float(np.mean(ins_aucs_cam)),
            "occlusion_mean_deletion_auc": float(np.mean(del_aucs_occ)),
            "occlusion_mean_insertion_auc": float(np.mean(ins_aucs_occ)),
        }

    report = {
        "run_name": run_name,
        "model_name": model_name,
        "temperature": temperature,
        "test_samples": len(y_true),
        "accuracy_with_95ci": {"point": acc_ci[0], "ci_low": acc_ci[1], "ci_high": acc_ci[2]},
        "macro_f1_with_95ci": {"point": f1_ci[0], "ci_low": f1_ci[1], "ci_high": f1_ci[2]},
        "metrics": metrics,
        "calibration_before": {k: v for k, v in raw_cal.items() if k != "bins"},
        "calibration_after": {k: v for k, v in post_cal.items() if k != "bins"},
        "clinical_penalty": penalty_res,
        "mcnemar_vs_baseline": mcnemar_res,
        "profiler": prof,
        "stress_test": stress_res,
        "xai_faithfulness": xai_res,
    }

    with open(out_dir / f"{run_name}_benchmark_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[BENCHMARK {run_name}] Acc={metrics['accuracy']*100:.2f}% "
        f"[{acc_ci[1]*100:.2f}%, {acc_ci[2]*100:.2f}%] | "
        f"MacroF1={metrics['macro_f1']:.4f} | ROC-AUC={metrics['macro_roc_auc_ovr']:.4f} | "
        f"ECE: {raw_cal['ece']:.4f}->{post_cal['ece']:.4f} | "
        f"AvgPenalty={penalty_res['average_penalty_per_scan']:.3f} | "
        f"P50={prof['p50_latency_ms']:.2f}ms",
        flush=True,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark trained Retinal OCT checkpoint.")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--baseline-run", default=None)
    parser.add_argument("--skip-stress", action="store_true")
    parser.add_argument("--skip-xai", action="store_true")
    args = parser.parse_args()

    evaluate_checkpoint(
        run_name=args.run_name,
        baseline_run_name=args.baseline_run,
        run_stress=not args.skip_stress,
        run_xai_faithfulness=not args.skip_xai,
    )

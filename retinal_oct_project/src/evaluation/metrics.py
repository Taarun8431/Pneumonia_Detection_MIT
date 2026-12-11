"""Multi-class clinical metrics, 95% bootstrap CIs, and McNemar significance testing."""

from typing import Dict, List, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from scipy.stats import binomtest


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    classes: List[str],
) -> Dict:
    """Compute comprehensive clinical metrics for multiclass OCT classification."""
    num_classes = len(classes)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=0
    )

    per_class = {}
    specificities = []
    for idx, cls in enumerate(classes):
        tp = float(cm[idx, idx])
        fn = float(np.sum(cm[idx, :]) - tp)
        fp = float(np.sum(cm[:, idx]) - tp)
        tn = float(np.sum(cm) - (tp + fn + fp))
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specificities.append(spec)
        per_class[cls] = {
            "precision": float(prec[idx]),
            "recall_sensitivity": float(rec[idx]),
            "specificity": float(spec),
            "f1_score": float(f1[idx]),
            "support": int(support[idx]),
        }

    y_true_onehot = np.eye(num_classes)[y_true]
    try:
        macro_roc_auc = float(roc_auc_score(y_true_onehot, y_probs, average="macro", multi_class="ovr"))
        weighted_roc_auc = float(roc_auc_score(y_true_onehot, y_probs, average="weighted", multi_class="ovr"))
        per_class_roc_auc = roc_auc_score(y_true_onehot, y_probs, average=None, multi_class="ovr")
        for idx, cls in enumerate(classes):
            per_class[cls]["roc_auc_ovr"] = float(per_class_roc_auc[idx])
    except ValueError:
        macro_roc_auc = 0.0
        weighted_roc_auc = 0.0

    try:
        macro_pr_auc = float(average_precision_score(y_true_onehot, y_probs, average="macro"))
        per_class_pr_auc = average_precision_score(y_true_onehot, y_probs, average=None)
        for idx, cls in enumerate(classes):
            per_class[cls]["pr_auc"] = float(per_class_pr_auc[idx])
    except ValueError:
        macro_pr_auc = 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(prec)),
        "macro_recall": float(np.mean(rec)),
        "macro_specificity": float(np.mean(specificities)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.average(f1, weights=support)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "macro_roc_auc_ovr": macro_roc_auc,
        "weighted_roc_auc_ovr": weighted_roc_auc,
        "macro_pr_auc": macro_pr_auc,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (point_estimate, ci_low_95, ci_high_95) using stratified/paired bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores.append(float(metric_fn(y_true[idx], y_pred[idx])))
    point = float(metric_fn(y_true, y_pred))
    low, high = np.percentile(scores, [2.5, 97.5])
    return point, float(low), float(high)


def mcnemar_significance_test(
    y_true: np.ndarray,
    pred_model_a: np.ndarray,
    pred_model_b: np.ndarray,
) -> Dict[str, float]:
    """Exact two-sided McNemar test comparing paired predictions of two models."""
    correct_a = (pred_model_a == y_true)
    correct_b = (pred_model_b == y_true)
    n_a_only = int(np.sum(correct_a & (~correct_b)))
    n_b_only = int(np.sum((~correct_a) & correct_b))
    total_discordant = n_a_only + n_b_only
    if total_discordant == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(n_a_only, n_b_only), n=total_discordant, p=0.5, alternative="two-sided").pvalue)
    return {
        "n_model_a_only_correct": n_a_only,
        "n_model_b_only_correct": n_b_only,
        "discordant_pairs": total_discordant,
        "p_value": p_val,
        "significant_at_0_05": bool(p_val < 0.05),
    }

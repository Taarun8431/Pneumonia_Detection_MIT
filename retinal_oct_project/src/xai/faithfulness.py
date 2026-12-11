"""Quantitative XAI faithfulness metrics: Deletion AUC and Insertion AUC."""

from typing import Dict
import numpy as np
import torch
import torch.nn.functional as F


def compute_deletion_insertion_auc(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    saliency_map: np.ndarray,
    class_idx: int,
    steps: int = 20,
) -> Dict[str, float]:
    """
    Evaluate causal faithfulness of a normalized [0, 1] saliency map (Petsiuk et al.):
    - Deletion AUC: progressively mask most salient pixels -> lower AUC means better localization.
    - Insertion AUC: progressively reveal most salient pixels -> higher AUC means better localization.
    """
    model.eval()
    device = input_tensor.device
    _, c, h, w = input_tensor.shape
    total_pixels = h * w
    order = np.argsort(saliency_map.reshape(-1))[::-1].copy()

    # Blurred/neutral baseline
    baseline = torch.zeros_like(input_tensor)
    del_scores = []
    ins_scores = []

    flat_orig = input_tensor.view(1, c, -1)
    flat_base = baseline.view(1, c, -1)

    fractions = np.linspace(0.0, 1.0, steps + 1)
    with torch.no_grad():
        for frac in fractions:
            k = int(round(frac * total_pixels))
            top_idx = torch.from_numpy(order[:k]).long().to(device)

            # Deletion: replace top-k salient pixels with baseline
            del_img = flat_orig.clone()
            if k > 0:
                del_img[:, :, top_idx] = flat_base[:, :, top_idx]
            del_prob = F.softmax(model(del_img.view(1, c, h, w)), dim=1)[0, class_idx].item()
            del_scores.append(float(del_prob))

            # Insertion: start from baseline and insert top-k salient pixels
            ins_img = flat_base.clone()
            if k > 0:
                ins_img[:, :, top_idx] = flat_orig[:, :, top_idx]
            ins_prob = F.softmax(model(ins_img.view(1, c, h, w)), dim=1)[0, class_idx].item()
            ins_scores.append(float(ins_prob))

    del_auc = float(np.trapezoid(del_scores, fractions))
    ins_auc = float(np.trapezoid(ins_scores, fractions))
    return {
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
        "deletion_curve": del_scores,
        "insertion_curve": ins_scores,
    }

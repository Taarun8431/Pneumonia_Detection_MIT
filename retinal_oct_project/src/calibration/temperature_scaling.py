"""Post-hoc Temperature Scaling and probability calibration evaluation."""

from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureScaler(nn.Module):
    """Single-parameter Temperature Scaling wrapper for multiclass logit calibration."""

    def __init__(self, initial_temp: float = 1.0) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(torch.tensor([np.log(initial_temp)], dtype=torch.float32))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temperature)
        return logits / temp

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 100) -> float:
        """Optimize temperature T on validation logits by minimizing NLL."""
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.05, max_iter=max_iter)

        logits = val_logits.detach().float()
        labels = val_labels.detach().long()

        def eval_loss():
            optimizer.zero_grad()
            loss = nll_criterion(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(eval_loss)
        return self.temperature


def compute_calibration_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Dict:
    """Compute Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and Brier Score."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_stats = []

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        prop_in_bin = float(np.mean(in_bin))
        if prop_in_bin > 0:
            acc_in_bin = float(np.mean(accuracies[in_bin]))
            conf_in_bin = float(np.mean(confidences[in_bin]))
            gap = abs(acc_in_bin - conf_in_bin)
            ece += prop_in_bin * gap
            mce = max(mce, gap)
            bin_stats.append({
                "bin_low": float(low),
                "bin_high": float(high),
                "count": int(np.sum(in_bin)),
                "accuracy": acc_in_bin,
                "confidence": conf_in_bin,
            })
        else:
            bin_stats.append({
                "bin_low": float(low),
                "bin_high": float(high),
                "count": 0,
                "accuracy": None,
                "confidence": None,
            })

    # Multiclass Brier Score
    num_classes = probs.shape[1]
    one_hot = np.eye(num_classes)[labels]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0))))

    return {
        "ece": float(ece),
        "mce": float(mce),
        "brier_score": brier,
        "nll": nll,
        "bins": bin_stats,
    }


def apply_temperature_numpy(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature scaling to numpy logits and return softmax probabilities."""
    scaled = logits / max(temperature, 1e-6)
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / np.sum(exp_s, axis=-1, keepdims=True)

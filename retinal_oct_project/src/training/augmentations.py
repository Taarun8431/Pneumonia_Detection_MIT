"""CutMix and MixUp batch-level augmented regularization for OCT training."""

from typing import Tuple
import numpy as np
import torch
import torch.nn.functional as F


def one_hot_labels(targets: torch.Tensor, num_classes: int, smoothing: float = 0.0) -> torch.Tensor:
    """Convert integer class indices into optionally label-smoothed one-hot vectors."""
    off_value = smoothing / num_classes
    on_value = 1.0 - smoothing + off_value
    y = torch.full((targets.size(0), num_classes), off_value, device=targets.device, dtype=torch.float32)
    return y.scatter_(1, targets.unsqueeze(1), on_value)


def _rand_bbox(size: Tuple[int, ...], lam: float) -> Tuple[int, int, int, int]:
    """Generate random CutMix bounding box coordinates."""
    _, _, h, w = size
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)

    cx = np.random.randint(w)
    cy = np.random.randint(h)

    x1 = int(np.clip(cx - cut_w // 2, 0, w))
    y1 = int(np.clip(cy - cut_h // 2, 0, h))
    x2 = int(np.clip(cx + cut_w // 2, 0, w))
    y2 = int(np.clip(cy + cut_h // 2, 0, h))
    return x1, y1, x2, y2


class CutMixMixUpRegulator:
    """Applies CutMix (alpha=0.3) and MixUp (alpha=0.2) with soft target blending."""

    def __init__(
        self,
        num_classes: int,
        cutmix_alpha: float = 0.3,
        mixup_alpha: float = 0.2,
        mix_prob: float = 0.5,
        cutmix_switch_prob: float = 0.5,
        label_smoothing: float = 0.05,
        mode: str = "both",
    ) -> None:
        self.num_classes = num_classes
        self.cutmix_alpha = cutmix_alpha
        self.mixup_alpha = mixup_alpha
        self.mix_prob = mix_prob
        self.cutmix_switch_prob = cutmix_switch_prob
        self.label_smoothing = label_smoothing
        self.mode = mode  # "none", "cutmix", "mixup", "both"

    def __call__(self, inputs: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        soft_targets = one_hot_labels(targets, self.num_classes, smoothing=self.label_smoothing)
        if self.mode == "none" or np.random.rand() > self.mix_prob:
            return inputs, soft_targets

        use_cutmix = (
            self.mode == "cutmix"
            or (self.mode == "both" and np.random.rand() < self.cutmix_switch_prob)
        )
        perm = torch.randperm(inputs.size(0), device=inputs.device)

        if use_cutmix and self.cutmix_alpha > 0:
            lam = float(np.random.beta(self.cutmix_alpha, self.cutmix_alpha))
            x1, y1, x2, y2 = _rand_bbox(inputs.shape, lam)
            mixed = inputs.clone()
            mixed[:, :, y1:y2, x1:x2] = inputs[perm, :, y1:y2, x1:x2]
            area_ratio = 1.0 - ((x2 - x1) * (y2 - y1) / float(inputs.size(-1) * inputs.size(-2)))
            mixed_targets = area_ratio * soft_targets + (1.0 - area_ratio) * soft_targets[perm]
            return mixed, mixed_targets

        if self.mixup_alpha > 0:
            lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
            mixed = lam * inputs + (1.0 - lam) * inputs[perm]
            mixed_targets = lam * soft_targets + (1.0 - lam) * soft_targets[perm]
            return mixed, mixed_targets

        return inputs, soft_targets

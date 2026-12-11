"""Clinical cost-sensitive soft-target losses."""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClinicalCostSensitiveLoss(nn.Module):
    """
    Soft-target cross-entropy loss with optional per-class clinical urgency weights.
    Supports continuous soft labels produced by CutMix/MixUp and label smoothing.
    """

    def __init__(self, class_weights: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        if self.class_weights is not None:
            weights = self.class_weights.to(logits.device)
            # Weight each sample by its soft target clinical urgency
            sample_weights = (soft_targets * weights.unsqueeze(0)).sum(dim=-1)
            per_sample_loss = -(soft_targets * log_probs).sum(dim=-1)
            return (per_sample_loss * sample_weights).mean()
        return -(soft_targets * log_probs).sum(dim=-1).mean()

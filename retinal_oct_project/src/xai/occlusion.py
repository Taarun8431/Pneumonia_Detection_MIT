"""Sliding-window Occlusion Sensitivity map for retinal OCT explainability."""

from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F


def compute_occlusion_sensitivity(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    class_idx: Optional[int] = None,
    patch_size: int = 28,
    stride: int = 14,
    baseline_value: float = 0.0,
) -> np.ndarray:
    """
    Compute occlusion sensitivity heatmap by sliding an occluding patch across the OCT slice
    and measuring probability drops for the target class.
    """
    model.eval()
    device = input_tensor.device
    _, _, h, w = input_tensor.shape

    with torch.no_grad():
        base_logits = model(input_tensor)
        base_probs = F.softmax(base_logits, dim=1)[0]
        if class_idx is None:
            class_idx = int(torch.argmax(base_probs).item())
        base_score = float(base_probs[class_idx].item())

    coords = []
    occluded_batch = []
    for y in range(0, h, stride):
        y2 = min(y + patch_size, h)
        for x in range(0, w, stride):
            x2 = min(x + patch_size, w)
            occ = input_tensor.clone()
            occ[:, :, y:y2, x:x2] = baseline_value
            occluded_batch.append(occ)
            coords.append((y, y2, x, x2))

    # Batch inference to fit cleanly in 4 GB VRAM
    drops = []
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(occluded_batch), batch_size):
            batch = torch.cat(occluded_batch[i : i + batch_size], dim=0).to(device)
            probs = F.softmax(model(batch), dim=1)[:, class_idx]
            drops.extend((base_score - probs).clamp(min=0.0).cpu().numpy().tolist())

    accum = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)
    for (y, y2, x, x2), drop in zip(coords, drops):
        accum[y:y2, x:x2] += float(drop)
        counts[y:y2, x:x2] += 1.0

    heatmap = accum / np.maximum(counts, 1.0)
    h_min, h_max = float(heatmap.min()), float(heatmap.max())
    if h_max - h_min > 1e-8:
        heatmap = (heatmap - h_min) / (h_max - h_min)
    else:
        heatmap = np.zeros_like(heatmap, dtype=np.float32)
    return heatmap

"""Superpixel LIME explainer for 2D Retinal OCT predictions."""

from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from lime import lime_image
from skimage.segmentation import mark_boundaries


def compute_lime_explanation(
    model: torch.nn.Module,
    image_rgb_uint8: np.ndarray,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    device: torch.device,
    class_idx: Optional[int] = None,
    num_samples: int = 300,
    num_features: int = 8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate LIME boundary overlay and positive-evidence heatmap mask.
    Returns (boundary_overlay_uint8, positive_importance_mask_float32).
    """
    model.eval()
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 1, 3)

    def predict_fn(images: np.ndarray) -> np.ndarray:
        arr = images.astype(np.float32) / 255.0
        arr = (arr - mean_arr) / std_arr
        tensor = torch.from_numpy(np.transpose(arr, (0, 3, 1, 2))).to(device)
        preds = []
        with torch.no_grad():
            for i in range(0, tensor.size(0), 32):
                logits = model(tensor[i : i + 32])
                preds.append(F.softmax(logits, dim=1).cpu().numpy())
        return np.vstack(preds)

    if class_idx is None:
        base_probs = predict_fn(image_rgb_uint8[None, ...])[0]
        class_idx = int(np.argmax(base_probs))

    explainer = lime_image.LimeImageExplainer(random_state=seed)
    explanation = explainer.explain_instance(
        image_rgb_uint8,
        predict_fn,
        top_labels=8,
        hide_color=0,
        num_samples=num_samples,
        random_seed=seed,
    )

    temp, mask = explanation.get_image_and_mask(
        class_idx,
        positive_only=True,
        num_features=num_features,
        hide_rest=False,
    )
    boundary_img = mark_boundaries(temp / 255.0, mask, color=(1.0, 0.9, 0.0))
    boundary_uint8 = np.clip(boundary_img * 255.0, 0, 255).astype(np.uint8)

    # Extract continuous weight map from local_exp for quantitative/heatmap overlay
    segments = explanation.segments
    heatmap = np.zeros(segments.shape, dtype=np.float32)
    for seg_id, weight in explanation.local_exp.get(class_idx, []):
        if weight > 0:
            heatmap[segments == seg_id] = float(weight)

    h_max = float(heatmap.max())
    if h_max > 1e-8:
        heatmap = heatmap / h_max

    return boundary_uint8, heatmap

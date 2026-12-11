"""Architecture-agnostic Grad-CAM for 2D Retinal OCT CNN/ConvNeXt models."""

from typing import Optional
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class OCTGradCAM:
    """Computes normalized Grad-CAM heatmaps on arbitrary convolutional target layers."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
        ]

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self.gradients = grad

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove_hooks()

    def generate(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Return 2D heatmap normalized to [0, 1] resized to input spatial shape."""
        self.model.eval()
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())

        self.model.zero_grad(set_to_none=True)
        score = logits[0, class_idx]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations/gradients.")

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations.detach(), dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        heatmap = cam.squeeze().cpu().numpy()

        h_min, h_max = float(heatmap.min()), float(heatmap.max())
        if h_max - h_min > 1e-8:
            heatmap = (heatmap - h_min) / (h_max - h_min)
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.float32)
        return heatmap.astype(np.float32)


def overlay_heatmap(image_rgb_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Superimpose Jet thermal heatmap onto uint8 RGB OCT image."""
    hm = cv2.resize(heatmap, (image_rgb_uint8.shape[1], image_rgb_uint8.shape[0]))
    colored = cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    blended = colored.astype(np.float32) * alpha + image_rgb_uint8.astype(np.float32) * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)

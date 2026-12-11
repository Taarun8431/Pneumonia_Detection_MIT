"""Pretrained model factory with CBAM-enhanced Xception and standardized Grad-CAM hooks."""

import os
from pathlib import Path
from typing import Tuple

_CACHE_DIR = Path(__file__).resolve().parents[2] / ".pretrained_cache"
if _CACHE_DIR.exists():
    os.environ.setdefault("TORCH_HOME", str(_CACHE_DIR))
    os.environ.setdefault("HF_HOME", str(_CACHE_DIR / "hf"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import timm
import torch
import torch.nn as nn

from src.models.attention import CBAM


SUPPORTED_MODELS = ("inception_v3", "xception", "xception_cbam", "convnext_tiny")


class XceptionCBAM(nn.Module):
    """Pretrained Xception augmented with residual CBAM spatial+channel attention."""

    def __init__(self, num_classes: int = 8, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "legacy_xception",
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )
        in_features = self.backbone.num_features  # 2048
        self.cbam = CBAM(in_channels=in_features, reduction=16, kernel_size=7)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(in_features, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        # Residual attention preserves pretrained feature identity while sharpening lesion focus
        return feats + self.cbam(feats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        pooled = self.pool(feats).flatten(1)
        return self.classifier(self.dropout(pooled))


def create_oct_model(
    model_name: str,
    num_classes: int = 8,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Create one of the supported OCT architectures with unified output head."""
    key = model_name.lower()
    if key == "inception_v3":
        return timm.create_model("inception_v3", pretrained=pretrained, num_classes=num_classes, drop_rate=dropout)
    if key == "xception":
        return timm.create_model("legacy_xception", pretrained=pretrained, num_classes=num_classes, drop_rate=dropout)
    if key == "xception_cbam":
        return XceptionCBAM(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    if key == "convnext_tiny":
        return timm.create_model("convnext_tiny", pretrained=pretrained, num_classes=num_classes, drop_rate=dropout)
    raise ValueError(f"Unsupported model_name='{model_name}'. Choose from {SUPPORTED_MODELS}")


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Return the final convolutional activation layer suitable for Grad-CAM."""
    key = model_name.lower()
    if key == "xception_cbam":
        return model.cbam
    if key == "xception":
        return model.act4
    if key == "inception_v3":
        return model.Mixed_7c
    if key == "convnext_tiny":
        return model.stages[-1]
    raise ValueError(f"No Grad-CAM target layer configured for '{model_name}'")


def get_normalization_stats(model_name: str) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Return channel mean/std matching each backbone's pretraining recipe."""
    key = model_name.lower()
    if key in {"xception", "xception_cbam", "inception_v3"}:
        return (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    # ConvNeXt ImageNet-1k standard
    return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

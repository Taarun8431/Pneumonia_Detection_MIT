"""PyTorch Dataset and anatomically sound OCT image transforms."""

import csv
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def build_oct_transforms(
    image_size: int,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    is_train: bool,
    horizontal_flip_p: float = 0.5,
    rotation_degrees: float = 10.0,
    brightness_jitter: float = 0.1,
    contrast_jitter: float = 0.1,
) -> transforms.Compose:
    """Build anatomically safe OCT transforms (no vertical flip)."""
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=horizontal_flip_p),
            transforms.RandomRotation(degrees=rotation_degrees),
            transforms.ColorJitter(brightness=brightness_jitter, contrast=contrast_jitter),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


class ManifestOCTDataset(Dataset):
    """PyTorch Dataset backed by the deduplicated, leakage-free clean_splits.csv manifest."""

    def __init__(
        self,
        manifest_csv: str | Path,
        split: str,
        classes: List[str],
        transform=None,
    ) -> None:
        self.manifest_csv = Path(manifest_csv)
        self.split = split.lower()
        self.classes = [c.upper() for c in classes]
        self.class_to_idx: Dict[str, int] = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []

        with open(self.manifest_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"].lower() == self.split:
                    cls_name = row["class"].upper()
                    if cls_name in self.class_to_idx:
                        self.samples.append((row["path"], self.class_to_idx[cls_name]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            tensor = self.transform(rgb) if self.transform is not None else transforms.ToTensor()(rgb)
        return tensor, label


def load_oct_image_for_inference(
    image_path: str | Path,
    image_size: int,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> Tuple[torch.Tensor, np.ndarray]:
    """Load an OCT scan as (tensor [1, 3, H, W], resized RGB uint8 numpy array)."""
    tf = build_oct_transforms(image_size, mean, std, is_train=False)
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        resized_rgb = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
        tensor = tf(rgb).unsqueeze(0)
    return tensor, np.asarray(resized_rgb, dtype=np.uint8)

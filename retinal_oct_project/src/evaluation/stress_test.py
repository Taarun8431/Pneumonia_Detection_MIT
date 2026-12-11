"""Environmental perturbation & radiographic stress testing (ISO/IEC 25010 reliability)."""

from typing import Callable, Dict, List
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


def add_gaussian_noise(pil_img: Image.Image, sigma: float = 0.03) -> Image.Image:
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    rng = np.random.default_rng(42)
    noisy = np.clip(arr + rng.normal(0.0, sigma, size=arr.shape), 0.0, 1.0)
    return Image.fromarray(np.uint8(noisy * 255.0))


def adjust_contrast(pil_img: Image.Image, factor: float = 1.2) -> Image.Image:
    arr = np.asarray(pil_img, dtype=np.float32)
    mean = arr.mean(axis=(0, 1), keepdims=True)
    adj = np.clip((arr - mean) * factor + mean, 0.0, 255.0)
    return Image.fromarray(np.uint8(adj))


def rotate_image(pil_img: Image.Image, angle_deg: float = 10.0) -> Image.Image:
    return pil_img.rotate(angle_deg, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))


def downsample_telemedicine(pil_img: Image.Image, low_res: int = 112) -> Image.Image:
    w, h = pil_img.size
    small = pil_img.resize((low_res, low_res), Image.Resampling.BILINEAR)
    return small.resize((w, h), Image.Resampling.BILINEAR)


STRESS_CONDITIONS: Dict[str, Callable[[Image.Image], Image.Image]] = {
    "Clean Baseline": lambda img: img,
    "Speckle Noise (Low sigma=0.03)": lambda img: add_gaussian_noise(img, 0.03),
    "Speckle Noise (Med sigma=0.08)": lambda img: add_gaussian_noise(img, 0.08),
    "High Contrast (+20%)": lambda img: adjust_contrast(img, 1.2),
    "Low Contrast (-20%)": lambda img: adjust_contrast(img, 0.8),
    "Scan Tilt (+10 deg)": lambda img: rotate_image(img, 10.0),
    "Scan Tilt (-10 deg)": lambda img: rotate_image(img, -10.0),
    "Low-Res Telemedicine (112x112)": lambda img: downsample_telemedicine(img, 112),
}


def run_stress_evaluation(
    model: torch.nn.Module,
    image_paths: List[str],
    labels: List[int],
    mean,
    std,
    image_size: int = 224,
    device: torch.device = torch.device("cpu"),
    max_samples: int = 800,
) -> Dict[str, Dict[str, float]]:
    """Evaluate accuracy and CNV urgent recall across 8 real-world OCT perturbations."""
    model.eval()
    base_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    # Stratified subsample if max_samples < len(image_paths) for fast evaluation
    if len(image_paths) > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(image_paths), size=max_samples, replace=False)
        eval_paths = [image_paths[i] for i in idx]
        eval_labels = np.array([labels[i] for i in idx])
    else:
        eval_paths = image_paths
        eval_labels = np.array(labels)

    results = {}
    for cond_name, perturb_fn in STRESS_CONDITIONS.items():
        preds = []
        batch_tensors = []
        for p in eval_paths:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                pert = perturb_fn(rgb)
                batch_tensors.append(base_tf(pert))

            if len(batch_tensors) == 32:
                x = torch.stack(batch_tensors).to(device)
                with torch.no_grad():
                    logits = model(x)
                    preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
                batch_tensors.clear()

        if batch_tensors:
            x = torch.stack(batch_tensors).to(device)
            with torch.no_grad():
                logits = model(x)
                preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())

        preds_arr = np.array(preds)
        acc = float(np.mean(preds_arr == eval_labels))
        # Class index 1 is CNV (alphabetical: AMD=0, CNV=1, ...)
        cnv_mask = eval_labels == 1
        cnv_recall = float(np.mean(preds_arr[cnv_mask] == 1)) if np.any(cnv_mask) else 0.0
        results[cond_name] = {
            "accuracy": acc,
            "cnv_urgent_recall": cnv_recall,
            "samples_evaluated": int(len(eval_labels)),
        }

    return results

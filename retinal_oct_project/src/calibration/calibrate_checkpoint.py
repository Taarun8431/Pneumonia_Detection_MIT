"""Standalone CLI to fit Temperature Scaling calibration on any saved OCT checkpoint."""

import argparse
import json
import torch
from torch.utils.data import DataLoader

from src.calibration.temperature_scaling import (
    TemperatureScaler,
    apply_temperature_numpy,
    compute_calibration_metrics,
)
from src.core.config import load_config
from src.core.reproducibility import get_device, seed_everything
from src.data.dataset import ManifestOCTDataset, build_oct_transforms
from src.models.factory import create_oct_model
from src.training.trainer import collect_logits_and_labels


def calibrate_saved_checkpoint(run_name: str) -> dict:
    cfg = load_config()
    seed_everything(cfg.project.seed)
    device = get_device()

    ckpt_path = cfg.paths.models_dir / f"{run_name}.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    classes = ckpt["classes"]
    mean = tuple(ckpt["mean"])
    std = tuple(ckpt["std"])

    model = create_oct_model(model_name, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    manifest_224 = cfg.paths.reports_dir / "clean_splits_224.csv"
    manifest_csv = manifest_224 if manifest_224.exists() else (cfg.paths.reports_dir / "clean_splits.csv")
    eval_tf = build_oct_transforms(cfg.data.image_size, mean, std, is_train=False)
    val_ds = ManifestOCTDataset(manifest_csv, "val", classes, transform=eval_tf)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    val_logits, val_labels = collect_logits_and_labels(model, val_loader, device, use_amp=False)
    val_np_labels = val_labels.numpy()

    raw_probs = torch.softmax(val_logits, dim=1).numpy()
    raw_cal = compute_calibration_metrics(raw_probs, val_np_labels)

    scaler = TemperatureScaler(initial_temp=1.0)
    opt_temp = scaler.fit(val_logits, val_labels)
    cal_probs = apply_temperature_numpy(val_logits.numpy(), opt_temp)
    post_cal = compute_calibration_metrics(cal_probs, val_np_labels)

    cal_payload = {
        "run_name": run_name,
        "model_name": model_name,
        "optimal_temperature": opt_temp,
        "val_before_calibration": {k: v for k, v in raw_cal.items() if k != "bins"},
        "val_after_calibration": {k: v for k, v in post_cal.items() if k != "bins"},
    }
    cal_path = cfg.paths.models_dir / f"{run_name}_calibration.json"
    with open(cal_path, "w", encoding="utf-8") as f:
        json.dump(cal_payload, f, indent=2)
    return cal_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit Temperature Scaling on validation set.")
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    res = calibrate_saved_checkpoint(args.run_name)
    print(json.dumps(res, indent=2))

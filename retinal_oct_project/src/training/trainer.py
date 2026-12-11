"""Reproducible AMP training pipeline with CutMix/MixUp, clinical loss, and post-hoc calibration."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score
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
from src.models.factory import create_oct_model, get_normalization_stats
from src.training.augmentations import CutMixMixUpRegulator
from src.training.losses import ClinicalCostSensitiveLoss


@torch.no_grad()
def collect_logits_and_labels(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
):
    model.eval()
    all_logits = []
    all_labels = []
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(inputs)
        all_logits.append(logits.float().cpu())
        all_labels.append(targets.long().cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def train_and_calibrate(
    model_name: str,
    run_name: str | None = None,
    aug_mode: str = "both",
    cost_sensitive: bool = True,
    epochs: int | None = None,
    lr: float | None = None,
    patience: int | None = None,
) -> Dict:
    cfg = load_config()
    seed_everything(cfg.project.seed)
    device = get_device()
    use_amp = bool(cfg.training.use_amp and device.type == "cuda")

    epochs = epochs or cfg.training.epochs
    lr = lr or cfg.training.learning_rate
    patience = patience or cfg.training.early_stopping_patience
    run_name = run_name or f"{model_name}_{aug_mode}_{'cost' if cost_sensitive else 'unweighted'}"

    classes = cfg.project.classes
    mean, std = get_normalization_stats(model_name)
    manifest_224 = cfg.paths.reports_dir / "clean_splits_224.csv"
    manifest_csv = manifest_224 if manifest_224.exists() else (cfg.paths.reports_dir / "clean_splits.csv")
    if not manifest_csv.exists():
        raise FileNotFoundError(f"Clean manifest not found at {manifest_csv}. Run src.data.clean_and_split first.")

    train_tf = build_oct_transforms(
        cfg.data.image_size,
        mean,
        std,
        is_train=True,
        horizontal_flip_p=cfg.augmentation.horizontal_flip_p,
        rotation_degrees=cfg.augmentation.rotation_degrees,
        brightness_jitter=cfg.augmentation.brightness_jitter,
        contrast_jitter=cfg.augmentation.contrast_jitter,
    )
    eval_tf = build_oct_transforms(cfg.data.image_size, mean, std, is_train=False)

    train_ds = ManifestOCTDataset(manifest_csv, "train", classes, transform=train_tf)
    val_ds = ManifestOCTDataset(manifest_csv, "val", classes, transform=eval_tf)

    nw = cfg.data.num_workers
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=False,
        persistent_workers=(nw > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.training.batch_size * 2,
        shuffle=False,
        num_workers=nw,
        pin_memory=False,
        persistent_workers=(nw > 0),
    )

    model = create_oct_model(model_name, num_classes=cfg.project.num_classes, pretrained=True).to(device)

    class_weights_tensor = None
    if cost_sensitive:
        class_weights_tensor = torch.tensor(
            [cfg.training.clinical_class_weights[c] for c in classes],
            dtype=torch.float32,
            device=device,
        )

    criterion = ClinicalCostSensitiveLoss(class_weights=class_weights_tensor)
    val_criterion = torch.nn.CrossEntropyLoss()
    regulator = CutMixMixUpRegulator(
        num_classes=cfg.project.num_classes,
        cutmix_alpha=cfg.augmentation.cutmix_alpha,
        mixup_alpha=cfg.augmentation.mixup_alpha,
        mix_prob=cfg.augmentation.mix_prob,
        cutmix_switch_prob=cfg.augmentation.cutmix_switch_prob,
        label_smoothing=cfg.training.label_smoothing,
        mode=aug_mode,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.training.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.paths.models_dir / f"{run_name}.pt"

    history: List[Dict] = []
    best_val_loss = float("inf")
    best_val_f1 = 0.0
    no_improve_epochs = 0
    cnv_idx = classes.index("CNV")

    print(f"[{run_name}] Device={device} | Train={len(train_ds)} | Val={len(val_ds)} | AMP={use_amp}", flush=True)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (inputs, targets) in enumerate(train_loader, start=1):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            mixed_inputs, soft_targets = regulator(inputs, targets)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(mixed_inputs)
                loss = criterion(logits, soft_targets) / cfg.training.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += float(loss.item() * cfg.training.grad_accum_steps * inputs.size(0))

            if step % cfg.training.grad_accum_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if step % 400 == 0:
                print(f"    Epoch {epoch:02d} step {step}/{len(train_loader)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        scheduler.step()
        train_loss = running_loss / len(train_ds)

        val_logits, val_labels = collect_logits_and_labels(model, val_loader, device, use_amp)
        val_loss = float(val_criterion(val_logits, val_labels).item())
        val_preds = torch.argmax(val_logits, dim=1).numpy()
        val_true = val_labels.numpy()

        val_acc = float(accuracy_score(val_true, val_preds))
        val_f1 = float(f1_score(val_true, val_preds, average="macro"))
        cnv_rec = float(recall_score(val_true == cnv_idx, val_preds == cnv_idx, zero_division=0))
        elapsed = time.perf_counter() - t0

        epoch_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
            "val_cnv_recall": cnv_rec,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "seconds": round(elapsed, 1),
        }
        history.append(epoch_row)
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | "
            f"ValAcc={val_acc*100:.2f}% | ValF1={val_f1:.4f} | CNV_Rec={cnv_rec*100:.2f}%",
            flush=True,
        )

        # Save best checkpoint on validation loss
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_f1 = val_f1
            no_improve_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": model_name,
                    "run_name": run_name,
                    "classes": classes,
                    "mean": mean,
                    "std": std,
                    "image_size": cfg.data.image_size,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_macro_f1": val_f1,
                    "aug_mode": aug_mode,
                    "cost_sensitive": cost_sensitive,
                    "seed": cfg.project.seed,
                },
                ckpt_path,
            )
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                print(f"  Early stopping triggered at epoch {epoch} (patience={patience}).", flush=True)
                break

    # Reload best weights and run post-hoc Temperature Scaling calibration
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    val_logits, val_labels = collect_logits_and_labels(model, val_loader, device, use_amp)
    val_np_labels = val_labels.numpy()

    raw_probs = torch.softmax(val_logits, dim=1).numpy()
    raw_cal = compute_calibration_metrics(raw_probs, val_np_labels)

    temp_scaler = TemperatureScaler(initial_temp=1.0)
    opt_temp = temp_scaler.fit(val_logits, val_labels)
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

    hist_path = cfg.paths.reports_dir / f"{run_name}_history.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump({"history": history, "calibration": cal_payload}, f, indent=2)

    print(
        f"[{run_name}] Done! Best ValLoss={best_val_loss:.4f}, Best ValF1={best_val_f1:.4f} | "
        f"Temp={opt_temp:.3f} | ECE: {raw_cal['ece']:.4f} -> {post_cal['ece']:.4f}",
        flush=True,
    )
    return cal_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and calibrate Retinal OCT model.")
    parser.add_argument("--model", required=True, choices=["inception_v3", "xception", "xception_cbam", "convnext_tiny"])
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--aug-mode", default="both", choices=["none", "cutmix", "mixup", "both"])
    parser.add_argument("--no-cost-sensitive", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    args = parser.parse_args()

    train_and_calibrate(
        model_name=args.model,
        run_name=args.run_name,
        aug_mode=args.aug_mode,
        cost_sensitive=not args.no_cost_sensitive,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
    )

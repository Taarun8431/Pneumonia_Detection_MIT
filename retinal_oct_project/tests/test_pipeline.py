"""Unit and boundary safety tests for RetinalVision-Calibrated modules."""

import sys
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config
from src.models.factory import create_oct_model, get_gradcam_target_layer
from src.training.augmentations import CutMixMixUpRegulator
from src.training.losses import ClinicalCostSensitiveLoss
from src.calibration.temperature_scaling import TemperatureScaler, compute_calibration_metrics
from src.triage.clinical_triage import evaluate_clinical_triage, compute_clinical_penalty_score
from src.xai.gradcam import OCTGradCAM


def test_config_loads():
    cfg = load_config()
    assert cfg.project.num_classes == 8
    assert len(cfg.project.classes) == 8


def test_model_forward_and_gradcam_shapes():
    for name in ("xception", "xception_cbam", "inception_v3", "convnext_tiny"):
        model = create_oct_model(name, num_classes=8, pretrained=False)
        model.eval()
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        assert out.shape == (2, 8), f"{name} returned {out.shape}"

        target_layer = get_gradcam_target_layer(model, name)
        with OCTGradCAM(model, target_layer) as cam:
            heatmap = cam.generate(x[:1], class_idx=1)
        assert heatmap.shape == (224, 224)
        assert 0.0 <= float(heatmap.min()) <= float(heatmap.max()) <= 1.0


def test_cutmix_mixup_and_loss():
    reg = CutMixMixUpRegulator(num_classes=8, mode="both", mix_prob=1.0)
    x = torch.randn(4, 3, 224, 224)
    y = torch.tensor([0, 1, 2, 7])
    mixed_x, soft_y = reg(x, y)
    assert mixed_x.shape == x.shape
    assert soft_y.shape == (4, 8)
    assert torch.allclose(soft_y.sum(dim=1), torch.ones(4), atol=1e-5)

    weights = torch.ones(8)
    loss_fn = ClinicalCostSensitiveLoss(weights)
    logits = torch.randn(4, 8, requires_grad=True)
    loss = loss_fn(logits, soft_y)
    loss.backward()
    assert torch.isfinite(loss)


def test_calibration_and_triage():
    logits = torch.randn(64, 8) * 3.0
    labels = torch.randint(0, 8, (64,))
    scaler = TemperatureScaler()
    temp = scaler.fit(logits, labels)
    assert temp > 0.0

    probs = torch.softmax(scaler(logits), dim=1).detach().numpy()
    cal = compute_calibration_metrics(probs, labels.numpy())
    assert 0.0 <= cal["ece"] <= 1.0

    cfg = load_config()
    p_cnv = np.array([0.02, 0.88, 0.02, 0.02, 0.02, 0.01, 0.01, 0.02])
    res = evaluate_clinical_triage(p_cnv, cfg.project.classes)
    assert res["predicted_class"] == "CNV"
    assert res["referral_tier"] == "Urgent"
    assert res["is_uncertain"] is False

    pen = compute_clinical_penalty_score(
        ["CNV", "NORMAL"],
        ["NORMAL", "CNV"],
        cfg.triage.tier_mapping,
        cfg.triage.penalty_matrix,
    )
    # Missing CNV->NORMAL = 100, false alarm NORMAL->CNV = 3 -> total 103
    assert pen["total_penalty_points"] == 103


if __name__ == "__main__":
    test_config_loads()
    test_model_forward_and_gradcam_shapes()
    test_cutmix_mixup_and_loss()
    test_calibration_and_triage()
    print("ALL UNIT TESTS PASSED")

"""Industry-standard boundary, determinism, and safety compliance tests (CPU-safe)."""

import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import load_config
from src.core.reproducibility import seed_everything
from src.data.dataset import load_oct_image_for_inference
from src.models.factory import create_oct_model
from src.triage.clinical_triage import evaluate_clinical_triage


def test_boundary_images_and_determinism():
    cfg = load_config()
    seed_everything(cfg.project.seed)
    model = create_oct_model("xception_cbam", num_classes=8, pretrained=False).eval()

    with tempfile.TemporaryDirectory() as tmpdir:
        for name, arr in [
            ("all_black.png", np.zeros((300, 500), dtype=np.uint8)),
            ("all_white.png", np.full((300, 500), 255, dtype=np.uint8)),
            ("tiny_grayscale.png", np.random.randint(0, 255, (64, 64), dtype=np.uint8)),
        ]:
            p = Path(tmpdir) / name
            Image.fromarray(arr).save(p)
            t1, rgb1 = load_oct_image_for_inference(p, 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            t2, _ = load_oct_image_for_inference(p, 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            assert t1.shape == (1, 3, 224, 224)
            assert rgb1.shape == (224, 224, 3)
            with torch.no_grad():
                o1 = model(t1)
                o2 = model(t2)
            assert torch.all(torch.isfinite(o1))
            assert torch.allclose(o1, o2, atol=1e-6)


def test_uncertainty_escalation_safety():
    cfg = load_config()
    # Ambiguous borderline prediction where DRUSEN=0.45 and CNV=0.40
    probs = np.array([0.05, 0.40, 0.02, 0.02, 0.02, 0.45, 0.02, 0.02], dtype=np.float64)
    res = evaluate_clinical_triage(
        probs,
        cfg.project.classes,
        entropy_threshold=cfg.triage.uncertainty_entropy_threshold,
        margin_threshold=cfg.triage.uncertainty_margin_threshold,
    )
    assert res["is_uncertain"] is True
    assert res["escalation_note"] is not None
    assert "CNV" in res["escalation_note"]


if __name__ == "__main__":
    test_boundary_images_and_determinism()
    test_uncertainty_escalation_safety()
    print("ALL INDUSTRY COMPLIANCE TESTS PASSED")

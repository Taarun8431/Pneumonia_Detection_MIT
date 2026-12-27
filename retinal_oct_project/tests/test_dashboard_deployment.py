"""Automated deployment, security, invariance, and Streamlit AppTest verification."""

import csv
import io
from pathlib import Path
import sys
import warnings

from PIL import Image
import numpy as np
from streamlit.testing.v1 import AppTest

WORKSPACE = Path(__file__).resolve().parents[2]
CXR_APP = WORKSPACE / "pneumonia_xray_project" / "src" / "app.py"
OCT_APP = WORKSPACE / "retinal_oct_project" / "src" / "ui" / "oct_dashboard.py"
CXR_SAMPLE = WORKSPACE / "pneumonia_xray_project" / "datasets" / "test" / "PNEUMONIA" / "person100_bacteria_475.jpeg"


def _make_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_cxr_invariance():
    import tempfile

    sys.path.insert(0, str(WORKSPACE / "pneumonia_xray_project" / "src"))
    from utils import get_model
    from staging import analyze_pneumonia_stage

    model = get_model()
    if CXR_SAMPLE.exists():
        res = analyze_pneumonia_stage(model, str(CXR_SAMPLE))
        assert abs(res["p_pneumonia"] - 0.82794) < 1e-4, f"Changed p_pneumonia: {res['p_pneumonia']}"
        assert res["stage_info"]["stage_num"] == 2
        assert res["rss_total"] == 9
        assert abs(res["lung_involvement_pct"] - 38.3056) < 1e-2
        print("PASS: CXR baseline metrics 100% invariant")
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            synth_path = Path(tmpdir) / "synthetic_cxr.png"
            arr = np.random.default_rng(11).integers(20, 220, (224, 224, 3), dtype=np.uint8)
            Image.fromarray(arr).save(synth_path)
            res = analyze_pneumonia_stage(model, str(synth_path))
            assert 0.0 <= float(res["p_pneumonia"]) <= 1.0
            assert res["stage_info"]["stage_num"] in {0, 1, 2, 3}
            assert 0 <= int(res["rss_total"]) <= 18
        print("PASS: CXR portable inference & staging verified (sample dataset omitted)")


def test_security_validators():
    sys.path.insert(0, str(WORKSPACE / "pneumonia_xray_project" / "src"))
    sys.path.insert(0, str(WORKSPACE / "retinal_oct_project"))
    from security_utils import validate_uploaded_image
    from src.core.validation import validate_uploaded_oct_image

    # Reject corrupt spoofed bytes
    for fn in (validate_uploaded_image, validate_uploaded_oct_image):
        try:
            fn(b"not_an_image_payload_<html><script>alert(1)</script>")
            raise AssertionError("Should have rejected invalid payload")
        except ValueError:
            pass

        # Reject empty bytes
        try:
            fn(b"")
            raise AssertionError("Should have rejected empty payload")
        except ValueError:
            pass

        # Reject oversized >20MB
        try:
            fn(b"0" * (20 * 1024 * 1024 + 10))
            raise AssertionError("Should have rejected >20MB upload")
        except ValueError:
            pass

        # Flag all-black low-signal scan
        meta = fn(_make_png_bytes(np.zeros((224, 224), dtype=np.uint8)))
        assert meta["low_signal_warning"] is True
        assert len(meta["scan_id"]) == 16

    print("PASS: Upload security & low-signal validators")


def test_streamlit_unified_and_standalone():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 1. Unified app default CXR mode
        at = AppTest.from_file(str(CXR_APP), default_timeout=60)
        at.run()
        assert not at.exception, f"Unified CXR startup exception: {at.exception}"

        # 2. Switch to Retinal OCT mode in unified app
        at.sidebar.radio[0].set_value("👁️ Retinal OCT (8-Class & Triage)")
        at.run()
        assert not at.exception, f"Unified OCT switch exception: {at.exception}"
        assert any("RetinalVision-Calibrated" in t.value for t in at.title)

        # 3. Standalone OCT app startup
        at_oct = AppTest.from_file(str(OCT_APP), default_timeout=60)
        at_oct.run()
        assert not at_oct.exception, f"Standalone OCT startup exception: {at_oct.exception}"

        st_deprecations = [
            str(w.message) for w in caught
            if "use_container_width" in str(w.message) or "streamlit" in str(w.filename).lower()
            and issubclass(w.category, DeprecationWarning)
        ]
        assert not st_deprecations, f"Streamlit deprecation warnings found: {st_deprecations}"

    print("PASS: Streamlit AppTest (CXR + OCT unified & standalone, 0 exceptions, 0 deprecations)")


def test_audit_reports_and_oct_inference():
    import csv
    import json
    import tempfile
    import numpy as np
    from PIL import Image
    import torch

    mit_root = Path(__file__).resolve().parents[2]
    cxr_root = mit_root / "pneumonia_xray_project"
    oct_root = mit_root / "retinal_oct_project"
    cxr_src = cxr_root / "src"

    # 1. Verify CXR audit report export and PHI / path stripping
    if str(cxr_src) not in sys.path:
        sys.path.insert(0, str(cxr_src))
    import security_utils as cxr_security
    import staging as cxr_staging
    import utils as cxr_utils

    cxr_sample = cxr_root / "datasets" / "test" / "PNEUMONIA" / "person100_bacteria_475.jpeg"
    with tempfile.TemporaryDirectory() as tmpdir:
        if cxr_sample.exists():
            cxr_bytes = cxr_sample.read_bytes()
            cxr_path_for_stage = cxr_sample
        else:
            synth_arr = np.random.default_rng(42).integers(20, 220, (256, 256, 3), dtype=np.uint8)
            synth_cxr = Path(tmpdir) / "synthetic_cxr.png"
            Image.fromarray(synth_arr).save(synth_cxr)
            cxr_bytes = synth_cxr.read_bytes()
            cxr_path_for_stage = synth_cxr

        cxr_meta = cxr_security.validate_uploaded_image(
            cxr_bytes, r"C:\private_hospital_dir\PHI\patient_john_doe.jpeg"
        )
        assert len(cxr_meta["scan_id"]) == 16
        cxr_model = cxr_utils.get_model()
        cxr_res = cxr_staging.analyze_pneumonia_stage(cxr_model, str(cxr_path_for_stage))
        cxr_json_str, cxr_txt_str = cxr_security.build_cxr_audit_report(
            cxr_meta,
            float(cxr_res["p_pneumonia"]),
            float(1.0 - cxr_res["p_pneumonia"]),
            "Bacterial Pneumonia",
            0.91,
            cxr_res,
        )
        cxr_payload = json.loads(cxr_json_str)
        assert cxr_payload["deidentified_scan_sha256_16"] == cxr_meta["scan_id"]
        assert "brixia_staging" in cxr_payload
        assert "disclaimer" in cxr_payload
        assert "=== PULMONARY CXR AI DIAGNOSTIC & STAGING REPORT ===" in cxr_txt_str
        for forbidden in ("patient_john_doe", "private_hospital_dir", "PHI", str(mit_root), str(tmpdir)):
            assert forbidden not in cxr_json_str, f"Leaked {forbidden!r} in CXR JSON report"
            assert forbidden not in cxr_txt_str, f"Leaked {forbidden!r} in CXR TXT report"

    # 2. Verify full OCT inference + OCTGradCAM + Temperature Scaling + Audit export
    if sys.modules.get("src") is not None:
        src_file = getattr(sys.modules["src"], "__file__", "") or ""
        if str(oct_root) not in str(src_file):
            for mod_name in [k for k in list(sys.modules) if k == "src" or k.startswith("src.")]:
                del sys.modules[mod_name]
    if str(oct_root) not in sys.path:
        sys.path.insert(0, str(oct_root))

    from src.calibration.temperature_scaling import apply_temperature_numpy
    from src.core.config import load_config
    from src.core.validation import build_oct_audit_report, validate_uploaded_oct_image
    from src.data.dataset import load_oct_image_for_inference
    from src.models.factory import create_oct_model, get_gradcam_target_layer
    from src.triage.clinical_triage import evaluate_clinical_triage
    from src.xai.gradcam import OCTGradCAM, overlay_heatmap

    cfg = load_config()
    manifest_csv = oct_root / "reports" / "clean_splits_224.csv"
    oct_test_path = None
    if manifest_csv.exists():
        with open(manifest_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("split", "").lower() == "test":
                    candidate = Path(row["path"])
                    if candidate.exists():
                        oct_test_path = candidate
                        break

    with tempfile.TemporaryDirectory() as tmpdir:
        if oct_test_path is None:
            synth_oct_arr = np.random.default_rng(7).integers(15, 235, (256, 256, 3), dtype=np.uint8)
            oct_test_path = Path(tmpdir) / "synthetic_oct.png"
            Image.fromarray(synth_oct_arr).save(oct_test_path)

        oct_bytes = oct_test_path.read_bytes()
        oct_meta = validate_uploaded_oct_image(oct_bytes)
        assert len(oct_meta["scan_id"]) == 16
        assert oct_meta["low_signal_warning"] is False

        ckpt_path = oct_root / "models" / "proposed_xception_cbam_clinical.pt"
        cal_path = oct_root / "models" / "proposed_xception_cbam_clinical_calibration.json"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model_name = ckpt["model_name"]
            classes = list(ckpt["classes"])
            mean = tuple(ckpt["mean"])
            std = tuple(ckpt["std"])
            image_size = int(ckpt["image_size"])
            oct_model = create_oct_model(model_name, num_classes=len(classes), pretrained=False)
            oct_model.load_state_dict(ckpt["model_state_dict"])
            oct_model.eval()
        else:
            model_name = "xception_cbam"
            classes = list(cfg.project.classes)
            mean, std, image_size = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), cfg.data.image_size
            oct_model = create_oct_model(model_name, num_classes=len(classes), pretrained=False).eval()

        temperature = 1.0
        if cal_path.exists():
            with open(cal_path, "r", encoding="utf-8") as f:
                temperature = float(json.load(f).get("optimal_temperature", 1.0))

        import io
        staged_img = Path(tmpdir) / "validated_oct.png"
        with Image.open(io.BytesIO(oct_bytes)) as im:
            im.convert("RGB").save(staged_img)
        tensor, rgb_uint8 = load_oct_image_for_inference(staged_img, image_size, mean, std)

        with torch.no_grad():
            logits = oct_model(tensor)
        probs = apply_temperature_numpy(logits.cpu().numpy(), temperature)[0]
        assert probs.shape == (len(classes),)
        assert abs(float(probs.sum()) - 1.0) < 1e-5

        triage = evaluate_clinical_triage(
            probs,
            classes,
            entropy_threshold=cfg.triage.uncertainty_entropy_threshold,
            margin_threshold=cfg.triage.uncertainty_margin_threshold,
        )
        assert triage["predicted_class"] in classes
        assert triage["referral_tier"] in {"Urgent", "Semi-Urgent", "Routine", "Observation"}

        target_layer = get_gradcam_target_layer(oct_model, model_name)
        with OCTGradCAM(oct_model, target_layer) as cam:
            heatmap = cam.generate(tensor, class_idx=classes.index(triage["predicted_class"]))
        overlay = overlay_heatmap(rgb_uint8, heatmap)
        assert heatmap.shape == (image_size, image_size)
        assert overlay.shape == (image_size, image_size, 3)

        oct_json_str, oct_txt_str = build_oct_audit_report(
            oct_meta, f"{model_name} (T={temperature:.4f})", triage
        )
        oct_payload = json.loads(oct_json_str)
        assert oct_payload["deidentified_scan_sha256_16"] == oct_meta["scan_id"]
        assert triage["predicted_class"] in oct_json_str
        assert "=== RETINAL OCT AI DIAGNOSTIC & CLINICAL TRIAGE REPORT ===" in oct_txt_str
        for forbidden in ("MAHE DATASET", "retinal_oct_project", str(mit_root), str(tmpdir)):
            assert forbidden not in oct_json_str, f"Leaked {forbidden!r} in OCT JSON report"
            assert forbidden not in oct_txt_str, f"Leaked {forbidden!r} in OCT TXT report"

    print("PASS: CXR & OCT audit report exports, PHI stripping, and full OCT inference + Grad-CAM")


if __name__ == "__main__":
    test_cxr_invariance()
    test_security_validators()
    test_audit_reports_and_oct_inference()
    test_streamlit_unified_and_standalone()
    print("ALL DEPLOYMENT TESTS PASSED")

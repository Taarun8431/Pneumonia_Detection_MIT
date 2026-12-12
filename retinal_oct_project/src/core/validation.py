"""Hospital-grade upload validation, low-signal screening, and de-identified OCT audit exports."""

from datetime import datetime, timezone
import hashlib
import io
import json
from typing import Dict, Tuple
import numpy as np
from PIL import Image, UnidentifiedImageError

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_IMAGE_PIXELS = 36_000_000        # Decompression bomb guard (~6000x6000)
LOW_SIGNAL_STD_THRESHOLD = 3.0


def validate_uploaded_oct_image(raw_bytes: bytes) -> Dict:
    """
    Validate uploaded OCT image bytes against size, format, decompression-bomb,
    and signal-variance guards without exposing local server paths.
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty. Please upload a valid PNG or JPG OCT scan.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded file exceeds the 20 MB maximum clinical upload limit.")

    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw_bytes)) as im2:
            im2.load()
            width, height = im2.size
            if width < 32 or height < 32:
                raise ValueError(f"Image dimensions ({width}x{height}) are too small for OCT analysis.")
            gray = np.asarray(im2.convert("L"), dtype=np.float32)
            intensity_std = float(np.std(gray))
            img_format = im2.format or "PNG"
    except Image.DecompressionBombError as exc:
        raise ValueError("Image resolution exceeds safe processing limits.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file. Please upload a valid JPG or PNG OCT scan.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit

    return {
        "width": int(width),
        "height": int(height),
        "format": img_format,
        "size_bytes": len(raw_bytes),
        "scan_id": hashlib.sha256(raw_bytes).hexdigest()[:16],
        "intensity_std": intensity_std,
        "low_signal_warning": intensity_std < LOW_SIGNAL_STD_THRESHOLD,
    }


def build_oct_audit_report(
    scan_meta: Dict,
    model_label: str,
    triage: Dict,
) -> Tuple[str, str]:
    """Build de-identified JSON and clinical TXT summary reports for Retinal OCT triage."""
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "report_type": "Retinal_OCT_Clinical_AI_Triage_Summary",
        "timestamp_utc": timestamp_utc,
        "deidentified_scan_sha256_16": scan_meta["scan_id"],
        "input_dimensions": f"{scan_meta['width']}x{scan_meta['height']}",
        "low_signal_quality_flag": scan_meta["low_signal_warning"],
        "model_used": model_label,
        "diagnosis": {
            "predicted_class": triage["predicted_class"],
            "full_name": triage["full_name"],
            "calibrated_confidence": round(triage["confidence"], 4),
            "runner_up_class": triage["runner_up_class"],
            "runner_up_confidence": round(triage["runner_up_confidence"], 4),
            "confidence_margin": round(triage["confidence_margin"], 4),
            "normalized_entropy": round(triage["normalized_entropy"], 4),
            "uncertainty_gate_triggered": triage["is_uncertain"],
        },
        "clinical_triage": {
            "referral_tier": triage["referral_tier"],
            "clinical_summary": triage["clinical_summary"],
            "recommended_action": triage["recommended_action"],
            "escalation_note": triage["escalation_note"],
        },
        "class_probabilities": {k: round(v, 4) for k, v in triage["class_probabilities"].items()},
        "disclaimer": "Clinical decision-support output only. Must be verified by a qualified ophthalmologist.",
    }

    txt_lines = [
        "=== RETINAL OCT AI DIAGNOSTIC & CLINICAL TRIAGE REPORT ===",
        f"Timestamp (UTC):     {timestamp_utc}",
        f"De-identified Scan:  {scan_meta['scan_id']} ({scan_meta['width']}x{scan_meta['height']})",
        f"Quality Flag:        {'LOW SIGNAL WARNING' if scan_meta['low_signal_warning'] else 'OK'}",
        f"Model / Ensemble:    {model_label}",
        f"Predicted Class:     {triage['predicted_class']} ({triage['full_name']})",
        f"Calibrated Conf:     {triage['confidence']*100:.1f}%",
        f"Referral Tier:       {triage['referral_tier']}",
        f"Uncertainty Gate:    {'TRIGGERED - SPECIALIST REVIEW' if triage['is_uncertain'] else 'Pass'} (Entropy={triage['normalized_entropy']:.3f}, Margin={triage['confidence_margin']:.2f})",
        f"Clinical Summary:    {triage['clinical_summary']}",
        f"Recommended Action:  {triage['recommended_action']}",
    ]
    if triage["escalation_note"]:
        txt_lines.append(f"Escalation Alert:    {triage['escalation_note']}")
    txt_lines.append("")
    txt_lines.append("Calibrated Class Probabilities:")
    for k, v in sorted(triage["class_probabilities"].items(), key=lambda x: x[1], reverse=True):
        txt_lines.append(f"  - {k:<7}: {v*100:.2f}%")
    txt_lines.extend(["", f"Disclaimer: {payload['disclaimer']}"])

    return json.dumps(payload, indent=2), "\n".join(txt_lines)

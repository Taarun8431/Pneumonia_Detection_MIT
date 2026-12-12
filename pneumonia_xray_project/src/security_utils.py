"""Hospital-grade upload validation, low-signal screening, and de-identified audit exports."""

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


def validate_uploaded_image(raw_bytes: bytes, filename: str = "scan") -> Dict:
    """
    Validate uploaded image bytes in memory against size, format, decompression-bomb,
    and signal-variance guards without exposing local server paths.
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty. Please upload a valid PNG or JPG medical scan.")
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
                raise ValueError(f"Image dimensions ({width}x{height}) are too small for diagnostic analysis.")
            gray = np.asarray(im2.convert("L"), dtype=np.float32)
            intensity_std = float(np.std(gray))
            intensity_mean = float(np.mean(gray))
            img_format = im2.format or "PNG"
    except Image.DecompressionBombError as exc:
        raise ValueError("Image resolution exceeds safe processing limits.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file. Please upload a valid JPG or PNG scan.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit

    scan_sha256_short = hashlib.sha256(raw_bytes).hexdigest()[:16]
    low_signal = intensity_std < LOW_SIGNAL_STD_THRESHOLD

    return {
        "width": int(width),
        "height": int(height),
        "format": img_format,
        "size_bytes": len(raw_bytes),
        "scan_id": scan_sha256_short,
        "intensity_mean": intensity_mean,
        "intensity_std": intensity_std,
        "low_signal_warning": low_signal,
    }


def build_cxr_audit_report(
    scan_meta: Dict,
    p_pneumonia: float,
    p_normal: float,
    etiology_label: str | None,
    etiology_conf: float | None,
    staging_res: Dict,
) -> Tuple[str, str]:
    """Build de-identified JSON and clinical TXT summary reports for CXR triage."""
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    stg = staging_res["stage_info"]

    payload = {
        "report_type": "Pulmonary_CXR_Clinical_AI_Summary",
        "timestamp_utc": timestamp_utc,
        "deidentified_scan_sha256_16": scan_meta["scan_id"],
        "input_dimensions": f"{scan_meta['width']}x{scan_meta['height']}",
        "low_signal_quality_flag": scan_meta["low_signal_warning"],
        "binary_prediction": {
            "verdict": "PNEUMONIA DETECTED" if p_pneumonia > 0.5 else "NORMAL",
            "pneumonia_probability": round(p_pneumonia, 4),
            "normal_probability": round(p_normal, 4),
        },
        "etiology_prediction": (
            {"label": etiology_label, "confidence": round(etiology_conf, 4)}
            if etiology_label is not None and etiology_conf is not None
            else None
        ),
        "brixia_staging": {
            "stage_name": stg["stage_name"],
            "rss_score": stg["rss_score"],
            "rss_max": 18,
            "lung_involvement_pct": round(stg["lung_involvement_pct"], 2),
            "care_setting": stg["care_setting"],
            "triage_recommendation": stg["triage_recommendation"],
            "zones": {
                zid: {
                    "location": zd["name"],
                    "score": zd["score"],
                    "severity": zd["severity"],
                    "active_area_pct": round(zd["active_ratio"] * 100.0, 2),
                }
                for zid, zd in staging_res["zone_results"].items()
            },
        },
        "disclaimer": "Clinical decision-support output only. Must be verified by a qualified clinician/radiologist.",
    }

    txt_lines = [
        "=== PULMONARY CXR AI DIAGNOSTIC & STAGING REPORT ===",
        f"Timestamp (UTC):     {timestamp_utc}",
        f"De-identified Scan:  {scan_meta['scan_id']} ({scan_meta['width']}x{scan_meta['height']})",
        f"Quality Flag:        {'LOW SIGNAL WARNING' if scan_meta['low_signal_warning'] else 'OK'}",
        f"Binary Verdict:      {payload['binary_prediction']['verdict']}",
        f"Pneumonia Prob:      {p_pneumonia*100:.1f}% | Normal Prob: {p_normal*100:.1f}%",
    ]
    if etiology_label is not None and etiology_conf is not None:
        txt_lines.append(f"Etiology Estimate:   {etiology_label} ({etiology_conf*100:.1f}%)")
    txt_lines.extend([
        f"Clinical Stage:      {stg['stage_name']}",
        f"Brixia RSS Score:    {stg['rss_score']} / 18",
        f"Lung Involvement:    {stg['lung_involvement_pct']:.1f}%",
        f"Care Setting:        {stg['care_setting']}",
        f"Triage Pathway:      {stg['triage_recommendation']}",
        "",
        "Zone Breakdown (0-3):",
    ])
    for zid, zd in staging_res["zone_results"].items():
        txt_lines.append(f"  - {zid} ({zd['name']}): {zd['score']}/3 ({zd['severity']}, {zd['active_ratio']*100:.1f}%)")
    txt_lines.extend(["", f"Disclaimer: {payload['disclaimer']}"])

    return json.dumps(payload, indent=2), "\n".join(txt_lines)

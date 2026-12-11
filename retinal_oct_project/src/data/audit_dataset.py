"""Forensic dataset audit: integrity, resolution, duplicate hashes, and patient leakage."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.core.config import load_config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute 64-bit perceptual difference hash for near-duplicate detection."""
    resized = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def extract_patient_id(filename: str, class_name: str) -> Optional[str]:
    """Extract patient identifier when encoded in standard OCT filenames."""
    stem = Path(filename).stem
    m = re.match(r"^[A-Za-z]+[-_](\d{4,})[-_]\d+$", stem)
    if m:
        return f"{class_name.upper()}-{m.group(1)}"
    return None


def locate_split_root(raw_dir: Path) -> Path:
    """Locate directory containing train/val/test folders regardless of nesting depth."""
    if (raw_dir / "train").is_dir():
        return raw_dir
    for candidate in sorted(raw_dir.rglob("train")):
        if candidate.is_dir() and ".complete" not in candidate.parts:
            return candidate.parent
    return raw_dir


def _inspect_single_image(task: Tuple[str, str, Path]) -> Tuple[Optional[Dict], Optional[str]]:
    split_name, class_name, img_path = task
    try:
        raw_bytes = img_path.read_bytes()
        b_hash = hashlib.sha256(raw_bytes).hexdigest()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            w, h = im.size
            mode = im.mode
            arr_bytes = np.asarray(im.convert("L"), dtype=np.uint8).tobytes()
            px_hash = hashlib.md5(arr_bytes).hexdigest()
            dhash = compute_dhash(im)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"{img_path} ({exc})"

    pid = extract_patient_id(img_path.name, class_name)
    return {
        "path": str(img_path),
        "split": split_name,
        "class": class_name,
        "width": w,
        "height": h,
        "mode": mode,
        "sha256": b_hash,
        "pixel_md5": px_hash,
        "dhash": dhash,
        "patient_id": pid,
    }, None


def audit_dataset(raw_dir: Path, reports_dir: Path, max_workers: int = 8) -> Dict:
    """Run full integrity, duplicate, and leakage audit on raw OCT dataset."""
    root = locate_split_root(raw_dir)
    tasks: List[Tuple[str, str, Path]] = []

    for split_dir in sorted([d for d in root.iterdir() if d.is_dir()]):
        split_name = split_dir.name.lower()
        for class_dir in sorted([d for d in split_dir.iterdir() if d.is_dir()]):
            class_name = class_dir.name.upper()
            for img_path in sorted(class_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                    tasks.append((split_name, class_name, img_path))

    print(f"Auditing {len(tasks)} images from {root}...", flush=True)

    records: List[Dict] = []
    corrupt_files: List[str] = []
    split_class_counts: Dict[str, Counter] = defaultdict(Counter)
    modes = Counter()
    widths: List[int] = []
    heights: List[int] = []
    byte_hash_map: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    pixel_hash_map: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    dhash_map: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
    patient_splits: Dict[str, set] = defaultdict(set)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, (rec, err) in enumerate(pool.map(_inspect_single_image, tasks, chunksize=64), start=1):
            if err is not None:
                corrupt_files.append(err)
            elif rec is not None:
                records.append(rec)
                split_class_counts[rec["split"]][rec["class"]] += 1
                modes[rec["mode"]] += 1
                widths.append(rec["width"])
                heights.append(rec["height"])
                if rec["patient_id"]:
                    patient_splits[rec["patient_id"]].add(rec["split"])
                meta = (rec["split"], rec["class"], rec["path"])
                byte_hash_map[rec["sha256"]].append(meta)
                pixel_hash_map[rec["pixel_md5"]].append(meta)
                dhash_map[rec["dhash"]].append(meta)
            if idx % 4000 == 0:
                print(f"  Processed {idx}/{len(tasks)} images...", flush=True)

    exact_byte_dup_groups = {h: v for h, v in byte_hash_map.items() if len(v) > 1}
    exact_pixel_dup_groups = {h: v for h, v in pixel_hash_map.items() if len(v) > 1}
    dhash_dup_groups = {h: v for h, v in dhash_map.items() if len(v) > 1}

    cross_split_byte_leaks = sum(
        1 for v in exact_byte_dup_groups.values() if len({item[0] for item in v}) > 1
    )
    cross_split_pixel_leaks = sum(
        1 for v in exact_pixel_dup_groups.values() if len({item[0] for item in v}) > 1
    )
    cross_split_dhash_leaks = sum(
        1 for v in dhash_dup_groups.values() if len({item[0] for item in v}) > 1
    )
    cross_split_patients = [pid for pid, sp in patient_splits.items() if len(sp) > 1]

    summary = {
        "dataset_root": str(root),
        "total_valid_images": len(records),
        "corrupt_images_count": len(corrupt_files),
        "corrupt_images": corrupt_files[:50],
        "split_class_counts": {k: dict(v) for k, v in split_class_counts.items()},
        "image_modes": dict(modes),
        "width_stats": {
            "min": int(min(widths)) if widths else 0,
            "median": float(np.median(widths)) if widths else 0.0,
            "max": int(max(widths)) if widths else 0,
        },
        "height_stats": {
            "min": int(min(heights)) if heights else 0,
            "median": float(np.median(heights)) if heights else 0.0,
            "max": int(max(heights)) if heights else 0,
        },
        "duplicate_audit": {
            "exact_byte_duplicate_groups": len(exact_byte_dup_groups),
            "exact_byte_extra_copies": sum(len(v) - 1 for v in exact_byte_dup_groups.values()),
            "cross_split_byte_leak_groups": cross_split_byte_leaks,
            "exact_pixel_duplicate_groups": len(exact_pixel_dup_groups),
            "exact_pixel_extra_copies": sum(len(v) - 1 for v in exact_pixel_dup_groups.values()),
            "cross_split_pixel_leak_groups": cross_split_pixel_leaks,
            "perceptual_dhash_duplicate_groups": len(dhash_dup_groups),
            "perceptual_dhash_extra_copies": sum(len(v) - 1 for v in dhash_dup_groups.values()),
            "cross_split_dhash_leak_groups": cross_split_dhash_leaks,
        },
        "patient_leakage_audit": {
            "total_identified_patients": len(patient_splits),
            "cross_split_patient_overlaps": len(cross_split_patients),
            "sample_overlapping_patients": cross_split_patients[:20],
        },
        "sample_filenames_per_class": {
            cls: [r["path"] for r in records if r["class"] == cls][:3]
            for cls in sorted({r["class"] for r in records})
        },
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "dataset_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    records_path = reports_dir / "dataset_manifest_raw.json"
    with open(records_path, "w", encoding="utf-8") as f:
        json.dump(records, f)

    return summary


if __name__ == "__main__":
    cfg = load_config()
    result = audit_dataset(cfg.paths.raw_dataset_dir, cfg.paths.reports_dir)
    print(json.dumps({k: v for k, v in result.items() if k != "sample_filenames_per_class"}, indent=2))

"""Clean raw Retinal OCT-C8 manifest by removing label conflicts and cross-split duplicates."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Dict, List

from src.core.config import load_config


SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}


def build_clean_manifest(reports_dir: Path) -> Dict:
    """
    Create a leakage-free, conflict-free manifest (`reports/clean_splits.csv`):
    1. Drop any perceptual dhash or pixel_md5 group that has >1 distinct class label (label collision).
    2. For same-class duplicate groups (exact or dhash near-duplicate), retain exactly 1 canonical
       copy prioritizing test > val > train to keep test/val evaluation sizes aligned with literature.
    3. Verify zero sha256 / pixel_md5 / dhash overlap across all splits.
    """
    raw_manifest_path = reports_dir / "dataset_manifest_raw.json"
    with open(raw_manifest_path, "r", encoding="utf-8") as f:
        records: List[Dict] = json.load(f)

    # Group by perceptual dhash and exact pixel_md5
    by_dhash: Dict[str, List[Dict]] = defaultdict(list)
    by_pixel: Dict[str, List[Dict]] = defaultdict(list)
    for rec in records:
        by_dhash[rec["dhash"]].append(rec)
        by_pixel[rec["pixel_md5"]].append(rec)

    conflicted_paths = set()
    conflict_details = []
    for key, group in by_dhash.items():
        classes_in_group = {g["class"] for g in group}
        if len(classes_in_group) > 1:
            for g in group:
                conflicted_paths.add(g["path"])
            conflict_details.append(
                [(g["split"], g["class"], Path(g["path"]).name) for g in group]
            )

    for key, group in by_pixel.items():
        classes_in_group = {g["class"] for g in group}
        if len(classes_in_group) > 1:
            for g in group:
                conflicted_paths.add(g["path"])

    # Filter out label conflicts first
    non_conflicting = [r for r in records if r["path"] not in conflicted_paths]

    # Sort deterministically by split priority (test -> val -> train) then path
    non_conflicting.sort(key=lambda r: (SPLIT_PRIORITY.get(r["split"], 99), r["path"]))

    seen_dhash = set()
    seen_pixel = set()
    seen_sha = set()
    clean_records: List[Dict] = []
    dropped_duplicates = 0

    for rec in non_conflicting:
        if rec["dhash"] in seen_dhash or rec["pixel_md5"] in seen_pixel or rec["sha256"] in seen_sha:
            dropped_duplicates += 1
            continue
        seen_dhash.add(rec["dhash"])
        seen_pixel.add(rec["pixel_md5"])
        seen_sha.add(rec["sha256"])
        clean_records.append(rec)

    # Sort nicely by split, class, path
    clean_records.sort(key=lambda r: (r["split"], r["class"], r["path"]))

    csv_path = reports_dir / "clean_splits.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "class", "path", "width", "height", "mode", "sha256", "pixel_md5", "dhash"],
        )
        writer.writeheader()
        for r in clean_records:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    # Post-cleaning verification
    split_counts: Dict[str, Counter] = defaultdict(Counter)
    for r in clean_records:
        split_counts[r["split"]][r["class"]] += 1

    clean_summary = {
        "raw_total": len(records),
        "dropped_label_conflict_images": len(conflicted_paths),
        "conflict_groups": conflict_details,
        "dropped_duplicate_copies": dropped_duplicates,
        "clean_total": len(clean_records),
        "clean_split_totals": {sp: sum(cnt.values()) for sp, cnt in split_counts.items()},
        "clean_split_class_counts": {sp: dict(cnt) for sp, cnt in split_counts.items()},
        "post_clean_unique_sha256": len({r["sha256"] for r in clean_records}),
        "post_clean_unique_pixel_md5": len({r["pixel_md5"] for r in clean_records}),
        "post_clean_unique_dhash": len({r["dhash"] for r in clean_records}),
        "manifest_csv": str(csv_path),
    }

    summary_path = reports_dir / "clean_dataset_audit.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(clean_summary, f, indent=2)

    return clean_summary


if __name__ == "__main__":
    cfg = load_config()
    summary = build_clean_manifest(cfg.paths.reports_dir)
    print(json.dumps(summary, indent=2))

"""Pre-resize and standardize clean OCT images to lossless 224x224 RGB PNGs for fast GPU training."""

from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from PIL import Image

from src.core.config import load_config


def prepare_224_cache(max_workers: int = 8) -> Path:
    cfg = load_config()
    manifest_in = cfg.paths.reports_dir / "clean_splits.csv"
    cache_root = cfg.paths.clean_dataset_dir / "images_224"
    cache_root.mkdir(parents=True, exist_ok=True)
    manifest_out = cfg.paths.reports_dir / "clean_splits_224.csv"

    with open(manifest_in, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def _process(row):
        src = Path(row["path"])
        dst_dir = cache_root / row["split"] / row["class"]
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{src.stem}.png"
        if not dst.exists():
            with Image.open(src) as im:
                rgb = im.convert("RGB").resize(
                    (cfg.data.image_size, cfg.data.image_size),
                    Image.Resampling.BILINEAR,
                )
                rgb.save(dst, format="PNG", compress_level=1)
        new_row = dict(row)
        new_row["path"] = str(dst)
        return new_row

    print(f"Preparing 224x224 lossless RGB cache for {len(rows)} images...", flush=True)
    updated_rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, nr in enumerate(pool.map(_process, rows, chunksize=64), start=1):
            updated_rows.append(nr)
            if idx % 4000 == 0:
                print(f"  Cached {idx}/{len(rows)} images...", flush=True)

    with open(manifest_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(updated_rows[0].keys()))
        writer.writeheader()
        writer.writerows(updated_rows)

    print(f"Cache complete: {manifest_out}", flush=True)
    return manifest_out


if __name__ == "__main__":
    prepare_224_cache()

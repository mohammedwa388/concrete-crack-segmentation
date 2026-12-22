"""Bonus: lossless run-length compression of the final crack masks (Pipeline C).

Runs Pipeline C on the 321 development images, compresses every mask with RLE
(src/compression.py), checks that decoding gives back exactly the same mask, and measures
the compression ratio = original bytes (1 byte per pixel) / compressed bytes.
Also compares with storing 8 pixels per byte (np.packbits), the simplest lossless packing.
Saves experiments/compression.csv and prints the averages.
Run from the project folder:  python experiments/compression_study.py
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import compression
import data
import pipeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "compression.csv"
with open(ROOT / "configs" / "pipeline_c.json", encoding="utf-8") as f:
    CONFIG = json.load(f)

pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs, seed=42)

rows = []
for image_path, mask_path in dev:
    image, truth = data.load_pair(image_path, mask_path)
    mask = pipeline.pipeline_c(image, CONFIG["enhance"], CONFIG["smooth"],
                               CONFIG["smooth_size"], CONFIG["d0"], CONFIG["block_size"],
                               CONFIG["c"], CONFIG["se_shape"], CONFIG["se_size"],
                               CONFIG["min_area"])
    start = time.time()
    first, runs, shape = compression.rle_encode(mask)
    decoded = compression.rle_decode(first, runs, shape)
    seconds = time.time() - start
    if not np.array_equal(decoded, mask):
        raise ValueError("RLE is not lossless on " + str(image_path))
    rle_size = compression.encoded_bytes(runs)
    packed_size = np.packbits(mask).size
    rows.append({"name": Path(image_path).name, "pixels": mask.size, "runs": len(runs),
                 "rle_bytes": rle_size, "rle_ratio": round(mask.size / rle_size, 2),
                 "packbits_ratio": round(mask.size / packed_size, 2),
                 "seconds": round(seconds, 4)})

with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

ratios = [row["rle_ratio"] for row in rows]
print("Development images:", len(rows), "- every mask decoded back exactly (lossless)")
print("RLE ratio  mean", round(float(np.mean(ratios)), 1), " min", min(ratios),
      " max", max(ratios))
print("packbits ratio (8 pixels per byte):", rows[0]["packbits_ratio"])
print("Encode + decode time per mask (s):",
      round(float(np.mean([row["seconds"] for row in rows])), 4))
print("Saved", OUT.relative_to(ROOT))

"""PSNR of every restoration filter, for two noise types at three levels (Lecture 6).

Noise is added to the first 10 development images with a fixed seed; each 3 x 3 filter tries
to remove it, and the PSNR against the clean image is averaged. Higher PSNR = better.
Results are printed and saved to experiments/restoration_psnr.csv.
Run from the project folder:  python experiments/restoration_psnr.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import metrics
import restoration

RESULTS = Path(__file__).resolve().parent / "restoration_psnr.csv"
SEED = 42

NOISES = [("gaussian", 10), ("gaussian", 20), ("gaussian", 30),
          ("salt_pepper", 0.02), ("salt_pepper", 0.05), ("salt_pepper", 0.10)]


def apply_filter(name, image):
    """Run one 3 x 3 restoration filter by name."""
    if name == "no filter":
        return image
    if name == "arithmetic mean":
        return restoration.arithmetic_mean_filter(image, 3)
    if name == "geometric mean":
        return restoration.geometric_mean_filter_np(image, 3)
    if name == "contraharmonic q=+1.5":
        return restoration.contraharmonic_mean_filter_np(image, 3, q=1.5)
    if name == "contraharmonic q=-1.5":
        return restoration.contraharmonic_mean_filter_np(image, 3, q=-1.5)
    if name == "median":
        return restoration.median_filter(image, 3)
    if name == "midpoint":
        return restoration.midpoint_filter(image, 3)
    if name == "alpha-trimmed d=4":
        return restoration.alpha_trimmed_mean_filter_np(image, 3, d=4)
    raise ValueError("Unknown filter: " + name)


FILTERS = ["no filter", "arithmetic mean", "geometric mean", "contraharmonic q=+1.5",
           "contraharmonic q=-1.5", "median", "midpoint", "alpha-trimmed d=4"]

pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs)
images = []
for image_path, mask_path in dev[:10]:
    image, truth = data.load_pair(image_path, mask_path)
    images.append(image)
print("Images:", len(images), "development images, seed", SEED)

# table[filter][noise] = average PSNR
table = {}
for name in FILTERS:
    table[name] = {}
    for kind, level in NOISES:
        values = []
        for clean in images:
            noisy = restoration.add_noise(clean, kind, level, seed=SEED)
            values.append(metrics.psnr(clean, apply_filter(name, noisy)))
        table[name][kind + " " + str(level)] = float(np.mean(values))

columns = []
for kind, level in NOISES:
    columns.append(kind + " " + str(level))

print()
print("Average PSNR in dB")
header = "filter".ljust(22)
for c in columns:
    header = header + c.replace("salt_pepper", "s&p").rjust(13)
print(header)
for name in FILTERS:
    line = name.ljust(22)
    for c in columns:
        line = line + str(round(table[name][c], 2)).rjust(13)
    print(line)

with open(RESULTS, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["filter"] + columns)
    for name in FILTERS:
        row = [name]
        for c in columns:
            row.append(round(table[name][c], 2))
        writer.writerow(row)
print()
print("Saved to experiments/restoration_psnr.csv")
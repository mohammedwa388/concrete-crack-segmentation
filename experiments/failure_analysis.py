"""Failure analysis: the 20 test images where Pipeline C has the lowest IoU.

Reads experiments/test_per_image.csv (made by final_test.py), runs Pipeline C again on the
20 worst images and draws each one in colour:
  green = crack found (correct), red = crack missed, blue = false alarm (wall marked crack)
It prints the list and saves the picture to experiments/figures/worst_20.png.
Run from the project folder (after final_test.py):  python experiments/failure_analysis.py
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import evaluate
import metrics
import pipeline

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "experiments" / "figures"
with open(ROOT / "configs" / "pipeline_c.json", encoding="utf-8") as f:
    CONFIG = json.load(f)

# Read the per-image results of Pipeline C on the test set
rows = []
with open(ROOT / "experiments" / "test_per_image.csv", encoding="utf-8") as f:
    for line in csv.DictReader(f):
        rows.append({"name": line["name"], "iou": float(line["iou"]),
                     "recall": float(line["recall"])})
worst_rows = evaluate.worst(rows, 20)

# Find the files of the worst images
pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs, seed=42)
paths = {}
for image_path, mask_path in test:
    paths[image_path.name] = (image_path, mask_path)

print("rank  image     IoU    recall  true area %  found area %")
plt.figure(figsize=(20, 15))
for rank, row in enumerate(worst_rows, start=1):
    image, truth = data.load_pair(paths[row["name"]][0], paths[row["name"]][1])
    mask = pipeline.pipeline_c(image, CONFIG["enhance"], CONFIG["smooth"],
                               CONFIG["smooth_size"], CONFIG["d0"],
                               CONFIG["block_size"], CONFIG["c"],
                               CONFIG["se_shape"], CONFIG["se_size"], CONFIG["min_area"])
    print(str(rank).rjust(4), " ", row["name"].ljust(8), str(row["iou"]).ljust(6),
          str(row["recall"]).ljust(7), str(round(metrics.area_percent(truth), 2)).ljust(12),
          round(metrics.area_percent(mask), 2))

    colour = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    colour[(mask == 1) & (truth == 1)] = [0, 200, 0]      # found
    colour[(mask == 0) & (truth == 1)] = [255, 0, 0]      # missed
    colour[(mask == 1) & (truth == 0)] = [0, 0, 255]      # false alarm
    plt.subplot(4, 5, rank)
    plt.imshow(colour)
    plt.title(str(rank) + ") " + row["name"] + "  IoU " + str(row["iou"]))
    plt.axis("off")

plt.savefig(FIGURES / "worst_20.png", dpi=60, bbox_inches="tight")
print()
print("Figure saved: experiments/figures/worst_20.png")
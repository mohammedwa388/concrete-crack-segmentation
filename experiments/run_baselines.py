"""Measure both baselines on the development set and print the results.

Run from the project folder:  python experiments/run_baselines.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import metrics
import pipeline

pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs)   # the test set is NOT used here
print("Development images:", len(dev))

trivial_iou = []
trivial_recall = []
simple_iou = []
simple_recall = []

start = time.time()
for number, (image_path, mask_path) in enumerate(dev, start=1):
    image, truth = data.load_pair(image_path, mask_path)

    predicted = pipeline.trivial_baseline(image)
    trivial_iou.append(metrics.iou(predicted, truth))
    trivial_recall.append(metrics.recall(predicted, truth))

    predicted = pipeline.simple_baseline(image)
    simple_iou.append(metrics.iou(predicted, truth))
    simple_recall.append(metrics.recall(predicted, truth))

    if number % 50 == 0:
        print("  done", number, "images")

seconds = time.time() - start
print()
print("Trivial baseline (threshold 127):")
print("  IoU    mean", round(np.mean(trivial_iou), 3), " std", round(np.std(trivial_iou), 3))
print("  Recall mean", round(np.mean(trivial_recall), 3))
print("Simple baseline (Otsu + 3x3 opening):")
print("  IoU    mean", round(np.mean(simple_iou), 3), " std", round(np.std(simple_iou), 3))
print("  Recall mean", round(np.mean(simple_recall), 3))
print()
print("Time per image:", round(seconds / len(dev), 2), "seconds")
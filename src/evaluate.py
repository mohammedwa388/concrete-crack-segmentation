"""Evaluation of a method on a set of image pairs, and the list of the worst images.

A "method" is any function that takes a uint8 grayscale image and returns a 0/1 mask,
for example pipeline.trivial_baseline.
Owner: Mohamed Waly (took over the Morphology & Evaluation work package)
"""
import time
from pathlib import Path

import numpy as np

import data
import metrics


def evaluate(pairs, method):
    """Run the method on every (image_path, mask_path) pair and measure the result.

    Returns a list with one dictionary per image:
    name, iou, recall, area_error (in percent) and seconds (time of the method only).
    """
    rows = []
    for image_path, mask_path in pairs:
        image, truth = data.load_pair(image_path, mask_path)
        start = time.time()
        predicted = method(image)
        seconds = time.time() - start
        row = {"name": Path(image_path).name,
               "iou": metrics.iou(predicted, truth),
               "recall": metrics.recall(predicted, truth),
               "area_error": metrics.area_error(predicted, truth),
               "seconds": seconds}
        rows.append(row)
    return rows


def summarize(rows):
    """Average the per-image rows: mean and std of IoU, mean recall, area error and time."""
    ious = []
    recalls = []
    area_errors = []
    seconds = []
    for row in rows:
        ious.append(row["iou"])
        recalls.append(row["recall"])
        area_errors.append(row["area_error"])
        seconds.append(row["seconds"])
    return {"iou_mean": float(np.mean(ious)),
            "iou_std": float(np.std(ious)),
            "recall_mean": float(np.mean(recalls)),
            "area_error_mean": float(np.mean(area_errors)),
            "seconds_mean": float(np.mean(seconds))}


def _iou_of(row):
    """Sorting key: the IoU of one row."""
    return row["iou"]


def worst(rows, count=20):
    """Return the `count` rows with the lowest IoU, the worst first."""
    return sorted(rows, key=_iou_of)[:count]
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
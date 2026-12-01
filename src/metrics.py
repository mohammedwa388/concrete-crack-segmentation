"""Metrics used everywhere in the project: IoU, recall, area error, MSE and PSNR.

Owner: Mohamed Waly (took over the Morphology & Evaluation work package)
"""

import numpy as np


def iou(predicted, truth):
    """Intersection over Union between two 0/1 masks.

    IoU = (pixels that are 1 in both) / (pixels that are 1 in at least one).
    If both masks have no crack at all, they agree perfectly, so the result is 1.
    """
    both = np.logical_and(predicted == 1, truth == 1)
    either = np.logical_or(predicted == 1, truth == 1)

    count_both = np.sum(both)
    count_either = np.sum(either)

    if count_either == 0:
        return 1.0
    return float(count_both / count_either)


def recall(predicted, truth):
    """Share of the true crack pixels that the prediction found.

    recall = (pixels that are 1 in both) / (pixels that are 1 in the truth).
    If the truth has no crack, there is nothing to miss, so the result is 1.
    """
    found = np.logical_and(predicted == 1, truth == 1)

    count_found = np.sum(found)
    count_truth = np.sum(truth == 1)

    if count_truth == 0:
        return 1.0
    return float(count_found / count_truth)

def area_percent(mask):
    """Crack area as a percentage of the whole image (mask is 0/1)."""
    count_crack = np.sum(mask == 1)
    count_all = mask.size
    return float(count_crack / count_all * 100)


def area_error(predicted, truth):
    """Absolute difference between the predicted and the true crack area, in percent."""
    return abs(area_percent(predicted) - area_percent(truth))


def mse(image_a, image_b):
    """Mean squared error between two images of the same size.

    The images are converted to float first: with uint8, 100 - 110 would give 246.
    """
    a = image_a.astype(np.float64)
    b = image_b.astype(np.float64)

    difference = a - b
    squared = difference * difference
    return float(np.mean(squared))


def psnr(image_a, image_b):
    """Peak signal-to-noise ratio in dB for 8-bit images: 10 * log10(255^2 / MSE).

    Identical images have MSE = 0, so the PSNR is infinite.
    """
    error = mse(image_a, image_b)
    if error == 0:
        return float("inf")
    return float(10 * np.log10(255 * 255 / error))
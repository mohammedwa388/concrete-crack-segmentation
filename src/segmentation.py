"""Thresholding and edge detection.

Owner: Yahia (Segmentation Engineer)
"""

import numpy as np


def fixed_threshold(image, value=127):
    """Mark every pixel darker than `value` as crack (1); everything else is 0.

    Cracks are darker than the wall, so "crack" means "smaller than the threshold".
    """
    mask = image < value
    return mask.astype(np.uint8)


def otsu_threshold_value(image):
    """Otsu's threshold for a uint8 image, written in NumPy.

    For every possible threshold t (0..255) the pixels are split into two classes:
    0..t (dark) and t+1..255 (bright). Otsu picks the t with the largest
    between-class variance:  w0 * w1 * (mean0 - mean1)^2.
    """
    counts = np.bincount(image.ravel(), minlength=256)
    total = image.size
    levels = np.arange(256)

    best_t = 0
    best_variance = -1.0
    for t in range(256):
        w0 = counts[: t + 1].sum() / total        # share of dark pixels
        w1 = 1.0 - w0                              # share of bright pixels
        if w0 == 0 or w1 == 0:
            continue
        mean0 = (levels[: t + 1] * counts[: t + 1]).sum() / counts[: t + 1].sum()
        mean1 = (levels[t + 1 :] * counts[t + 1 :]).sum() / counts[t + 1 :].sum()
        variance = w0 * w1 * (mean0 - mean1) ** 2
        if variance > best_variance:
            best_variance = variance
            best_t = t
    return best_t


def otsu_threshold(image):
    """Mark pixels at or below Otsu's threshold as crack (1)."""
    t = otsu_threshold_value(image)
    mask = image <= t
    return mask.astype(np.uint8)
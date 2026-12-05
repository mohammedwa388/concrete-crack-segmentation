"""Thresholding and edge detection.

Owner: Yahia (Segmentation Engineer)
"""

import numpy as np
import cv2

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


def convolve_np(image, kernel):
    """Slide a small kernel over the image and add up kernel x pixels (NumPy cv2.filter2D).

    Like cv2.filter2D this is correlation (the kernel is not flipped). The image is padded by
    repeating its edge pixels. The result is float64, so negative answers are kept.
    """
    k_rows, k_cols = kernel.shape
    pad_r = k_rows // 2
    pad_c = k_cols // 2
    padded = np.pad(image.astype(np.float64), ((pad_r, pad_r), (pad_c, pad_c)), mode="edge")
    height, width = image.shape

    result = np.zeros((height, width))
    for dy in range(k_rows):
        for dx in range(k_cols):
            result = result + kernel[dy, dx] * padded[dy : dy + height, dx : dx + width]
    return result
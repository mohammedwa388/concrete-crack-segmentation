"""Baselines and the full pipelines (A, B, C).

Owner: Yahia (baselines) and Mohamed Waly (pipelines)
"""

import cv2
import numpy as np
import enhancement
import segmentation


def trivial_baseline(image):
    """Trivial baseline from the project brief: fixed global threshold of 127."""
    return segmentation.fixed_threshold(image, 127)


def simple_baseline(image):
    """Simple baseline from the project brief: Otsu threshold, then one 3 x 3 opening.

    The opening removes white specks smaller than the 3 x 3 square.
    """
    mask = segmentation.otsu_threshold(image)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask

def pipeline_a(image, method="stretch", threshold=100):
    """Pipeline A: one spatial enhancement (Lecture 3), then one global threshold.

    method "stretch":  contrast stretching, so every image uses the full range 0..255
    method "equalize": histogram equalization
    After the enhancement, pixels darker than `threshold` are crack.
    In: uint8 grayscale 0..255.  Out: uint8 mask of 0/1, same size.
    """
    if method == "stretch":
        enhanced = enhancement.contrast_stretching_np(image)
    elif method == "equalize":
        enhanced = enhancement.histogram_equalization_np(image)
    else:
        raise ValueError("Unknown method: " + method)
    return segmentation.fixed_threshold(enhanced, threshold)
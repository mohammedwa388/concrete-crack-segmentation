"""Baselines and the full pipelines (A, B, C).

Owner: Yahia (baselines) and Mohamed Waly (pipelines)
"""

import cv2
import numpy as np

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
"""Binary morphology, clean-up and measurement of the crack mask.

All masks are uint8 arrays of 0 (background) and 1 (crack).
Owner: Mohamed Waly (took over the Morphology & Evaluation work package)
"""

import cv2
import numpy as np


def structuring_element(shape, size):
    """A size x size structuring element of 0/1: "square", "cross" or "disk"."""
    if shape == "square":
        return np.ones((size, size), dtype=np.uint8)
    if shape == "cross":
        return cv2.getStructuringElement(cv2.MORPH_CROSS, (size, size))
    if shape == "disk":
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    raise ValueError("Unknown shape: " + shape)
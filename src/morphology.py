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


def erode_np(mask, element):
    """Erosion in NumPy: a pixel stays 1 only if every 1 of the element lands on a 1.

    The mask is padded with 1s, so the border does not eat the crack (same as cv2.erode).
    """
    k_rows, k_cols = element.shape
    pad_r = k_rows // 2
    pad_c = k_cols // 2
    padded = np.pad(mask, ((pad_r, pad_r), (pad_c, pad_c)), constant_values=1)
    height, width = mask.shape

    result = np.ones((height, width), dtype=np.uint8)
    for dy in range(k_rows):
        for dx in range(k_cols):
            if element[dy, dx] == 1:
                result = result & padded[dy : dy + height, dx : dx + width]
    return result


def dilate_np(mask, element):
    """Dilation in NumPy: a pixel becomes 1 if any 1 of the element lands on a 1.

    The mask is padded with 0s (same as cv2.dilate).
    """
    k_rows, k_cols = element.shape
    pad_r = k_rows // 2
    pad_c = k_cols // 2
    padded = np.pad(mask, ((pad_r, pad_r), (pad_c, pad_c)), constant_values=0)
    height, width = mask.shape

    result = np.zeros((height, width), dtype=np.uint8)
    for dy in range(k_rows):
        for dx in range(k_cols):
            if element[dy, dx] == 1:
                result = result | padded[dy : dy + height, dx : dx + width]
    return result

def opening(mask, element):
    """Opening = erosion, then dilation: removes specks smaller than the element."""
    return dilate_np(erode_np(mask, element), element)


def closing(mask, element):
    """Closing = dilation, then erosion: fills small gaps and joins broken crack pieces."""
    return erode_np(dilate_np(mask, element), element)
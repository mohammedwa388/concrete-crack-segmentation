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

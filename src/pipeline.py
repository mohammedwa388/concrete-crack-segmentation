"""Baselines and the full pipelines (A, B, C).

Owner: Yahia (baselines) and Mohamed Waly (pipelines)
"""

import cv2
import numpy as np
import enhancement
import frequency
import morphology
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


def enhance_image(image, method):
    """Enhancement stage: "none", "stretch" (contrast stretching) or "equalize"."""
    if method == "none":
        return image
    if method == "stretch":
        return enhancement.contrast_stretching_np(image)
    if method == "equalize":
        return enhancement.histogram_equalization_np(image)
    raise ValueError("Unknown enhancement: " + method)


def smooth_image(image, method, size=3, d0=60):
    """Noise-removal stage: "none", "median", "gaussian" (spatial) or "frequency".

    "frequency" is a Gaussian low-pass filter with cutoff d0, applied in the frequency domain.
    """
    if method == "none":
        return image
    if method == "median":
        return enhancement.median_filter_np(image, size)
    if method == "gaussian":
        return enhancement.gaussian_filter(image, size)
    if method == "frequency":
        low_pass = frequency.gaussian_lowpass(image.shape, d0)
        return frequency.apply_frequency_filter(image, low_pass)
    raise ValueError("Unknown smoothing: " + method)


def pipeline_b(image, enhance="stretch", smooth="median", smooth_size=3, d0=60,
               block_size=31, c=30):
    """Pipeline B = Pipeline A + noise removal + adaptive threshold.

    In: uint8 grayscale 0..255.  Each stage keeps uint8 0..255.  Out: uint8 mask of 0/1.
    """
    enhanced = enhance_image(image, enhance)
    smoothed = smooth_image(enhanced, smooth, smooth_size, d0)
    return segmentation.adaptive_threshold(smoothed, block_size, c)


def clean_mask(mask, se_shape="square", se_size=5, min_area=30):
    """Morphological clean-up of a 0/1 mask (the extra stage of Pipeline C).

    1) closing joins broken pieces of a crack
    2) holes inside the crack are filled
    3) groups smaller than min_area pixels are removed (specks of wall texture)
    """
    element = morphology.structuring_element(se_shape, se_size)
    mask = morphology.closing(mask, element)
    mask = morphology.fill_holes(mask)
    mask = morphology.remove_small_objects(mask, min_area)
    return mask


def pipeline_c(image, enhance="stretch", smooth="median", smooth_size=3, d0=60,
               block_size=31, c=30, se_shape="square", se_size=5, min_area=30):
    """Pipeline C = Pipeline B + morphological clean-up.  Out: uint8 mask of 0/1."""
    mask = pipeline_b(image, enhance, smooth, smooth_size, d0, block_size, c)
    return clean_mask(mask, se_shape, se_size, min_area)

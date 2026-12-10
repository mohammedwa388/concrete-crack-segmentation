"""Noise models and restoration filters.

Owner: Mohamed Hosny (Restoration & Frequency Engineer)
"""
import cv2
import numpy as np


def add_noise(image, kind, level, seed=0):
    """Return a noisy copy of a uint8 image. The same seed always gives the same noise.

    kind and level:
      "gaussian"     level = standard deviation in gray values (e.g. 10, 20, 30)
      "salt_pepper"  level = share of pixels that become black or white (e.g. 0.02, 0.05)
      "speckle"      level = standard deviation of the multiplied noise (e.g. 0.1, 0.2)
      "poisson"      level is not used: Poisson noise depends on the pixel values themselves
    """
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float64)

    if kind == "gaussian":
        noise = rng.normal(0, level, image.shape)
        noisy = noisy + noise

    elif kind == "salt_pepper":
        chance = rng.random(image.shape)
        noisy[chance < level / 2] = 0                            # pepper (black)
        noisy[(chance >= level / 2) & (chance < level)] = 255    # salt (white)

    elif kind == "speckle":
        noise = rng.normal(0, level, image.shape)
        noisy = noisy + noisy * noise

    elif kind == "poisson":
        noisy = rng.poisson(noisy).astype(np.float64)

    else:
        raise ValueError("Unknown noise kind: " + kind)

    noisy = np.clip(noisy, 0, 255)
    return noisy.astype(np.uint8)


 def _neighbour_stack(image, size):
    """All size x size neighbours of every pixel, stacked: shape (size * size, height, width).

    The image is padded by repeating its edge pixels (like cv2.BORDER_REPLICATE).
    """
    half = size // 2
    padded = np.pad(image.astype(np.float64), half, mode="edge")
    height, width = image.shape

    layers = []
    for dy in range(size):
        for dx in range(size):
            layers.append(padded[dy : dy + height, dx : dx + width])
    return np.stack(layers)


def _to_uint8(values):
    """Round, keep inside 0..255 and turn back into a uint8 image."""
    return np.clip(np.round(values), 0, 255).astype(np.uint8)


def arithmetic_mean_filter(image, size=3):
    """Arithmetic mean filter (Lecture 6): the average of the neighbours, with OpenCV."""
    return cv2.blur(image, (size, size), borderType=cv2.BORDER_REPLICATE)


def geometric_mean_filter_np(image, size=3):
    """Geometric mean filter (Lecture 6): (product of the neighbours) ^ (1 / number of them).

    Computed as exp(mean(log(f + 1))) - 1: the log turns the product into a sum,
    and the +1 stops one black pixel (0) from making the whole product 0.
    """
    stack = _neighbour_stack(image, size)
    result = np.exp(np.mean(np.log(stack + 1), axis=0)) - 1
    return _to_uint8(result)

def contraharmonic_mean_filter_np(image, size=3, q=1.5):
    """Contraharmonic mean filter (Lecture 6):  sum(f ^ (q + 1)) / sum(f ^ q).

    q > 0 removes pepper (black) noise, q < 0 removes salt (white) noise.
    1 is added first so that 0 is never raised to a negative power.
    """
    stack = _neighbour_stack(image, size) + 1
    top = np.sum(stack ** (q + 1), axis=0)
    bottom = np.sum(stack**q, axis=0)
    return _to_uint8(top / bottom - 1)

def median_filter(image, size=3):
    """Median filter (Lecture 6): the middle neighbour, with OpenCV."""
    return cv2.medianBlur(image, size)


def max_filter_np(image, size=3):
    """Max filter (Lecture 6): the brightest neighbour. Removes pepper noise (= cv2.dilate)."""
    stack = _neighbour_stack(image, size)
    return np.max(stack, axis=0).astype(np.uint8)


def min_filter_np(image, size=3):
    """Min filter (Lecture 6): the darkest neighbour. Removes salt noise (= cv2.erode)."""
    stack = _neighbour_stack(image, size)
    return np.min(stack, axis=0).astype(np.uint8)


def midpoint_filter(image, size=3):
    """Midpoint filter (Lecture 6): halfway between the darkest and the brightest neighbour."""
    stack = _neighbour_stack(image, size)
    result = (np.max(stack, axis=0) + np.min(stack, axis=0)) / 2
    return _to_uint8(result)

    def alpha_trimmed_mean_filter_np(image, size=3, d=2):
     """Alpha-trimmed mean filter (Lecture 6).

    Sort the neighbours, drop the d/2 darkest and the d/2 brightest, and average the rest.
    d = 0 gives the mean; d = size * size - 1 gives the median.
    """
    stack = np.sort(_neighbour_stack(image, size), axis=0)
    cut = d // 2
    kept = stack[cut : stack.shape[0] - cut]
    return _to_uint8(np.mean(kept, axis=0))
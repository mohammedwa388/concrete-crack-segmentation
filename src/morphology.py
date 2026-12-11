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

def fill_holes(mask):
    """Fill background pockets that are completely surrounded by crack.

    The background that touches the image border is flooded from a corner; any background
    the flood cannot reach is a hole, and it becomes crack.
    """
    height, width = mask.shape
    framed = np.zeros((height + 2, width + 2), dtype=np.uint8)   # 1-pixel frame of background
    framed[1:-1, 1:-1] = mask
    flood_mask = np.zeros((height + 4, width + 4), dtype=np.uint8)
    cv2.floodFill(framed, flood_mask, (0, 0), 1)
    holes = framed[1:-1, 1:-1] == 0
    return mask | holes.astype(np.uint8)


def remove_small_objects(mask, min_area):
    """Delete every connected group of crack pixels smaller than min_area pixels.

    Pixels are connected through their 8 neighbours (8-adjacency, Lecture 2).
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=np.uint8)        # keep[label] = 1 means "this group stays"
    for label in range(1, count):                 # label 0 is the background
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            keep[label] = 1
    return keep[labels]

def measure(mask):
    """Count the crack pieces, the crack area (%) and the box around all crack pixels."""
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    area_percent = float(mask.sum() / mask.size * 100)

    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        box = None
    else:
        # box = (left x, top y, right x, bottom y)
        box = (int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max()))

    return {"pieces": count - 1, "area_percent": area_percent, "box": box}


def decide(area_percent, limit=0.5):
    """The final decision: a crack covering more than `limit` percent needs an inspection."""
    if area_percent > limit:
        return "needs inspection"
    return "no action"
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


# Edge masks from the lectures. Roberts is 2 x 2, so it sits inside a 3 x 3 of zeros.
ROBERTS_X = np.array([[0, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float64)
ROBERTS_Y = np.array([[0, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
PREWITT_Y = PREWITT_X.T
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = SOBEL_X.T
LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def gradient_magnitude(image, kernel_x, kernel_y):
    """Edge strength:  sqrt(gx^2 + gy^2)  where gx, gy come from the two masks."""
    gx = convolve_np(image, kernel_x)
    gy = convolve_np(image, kernel_y)
    return np.sqrt(gx * gx + gy * gy)


def roberts_edges(image):
    """Roberts cross gradient magnitude."""
    return gradient_magnitude(image, ROBERTS_X, ROBERTS_Y)


def prewitt_edges(image):
    """Prewitt gradient magnitude."""
    return gradient_magnitude(image, PREWITT_X, PREWITT_Y)


def sobel_edges(image):
    """Sobel gradient magnitude (Sobel gives the centre row/column a weight of 2)."""
    return gradient_magnitude(image, SOBEL_X, SOBEL_Y)


def laplacian_edges(image):
    """Absolute Laplacian (second derivative): large where the brightness changes suddenly."""
    return np.abs(convolve_np(image, LAPLACIAN))


def log_edges(image, sigma=2.0):
    """Laplacian of Gaussian (LoG): Gaussian smoothing first, so noise gives fewer edges."""
    smooth = cv2.GaussianBlur(image.astype(np.float64), (0, 0), sigma,
                              borderType=cv2.BORDER_REPLICATE)
    return np.abs(convolve_np(smooth, LAPLACIAN))


def strongest_pixels(response, percent=2.0):
    """Turn an edge-strength map into a 0/1 mask: keep the strongest `percent` % of pixels."""
    limit = np.percentile(response, 100 - percent)
    mask = response >= limit
    return mask.astype(np.uint8)


def adaptive_threshold(image, block_size=31, c=30):
    """Adaptive (local mean) threshold: a pixel is crack if it is darker than the average of
    its block_size x block_size neighbourhood by at least c gray levels.

    Every pixel gets its own threshold, so uneven lighting does not matter. It gives the same
    mask as cv2.adaptiveThreshold with ADAPTIVE_THRESH_MEAN_C and THRESH_BINARY_INV.
    """
    local_mean = cv2.blur(image.astype(np.float64), (block_size, block_size),
                          borderType=cv2.BORDER_REPLICATE)
    mask = image <= np.round(local_mean) - c
    return mask.astype(np.uint8)

"""Point transformations, histograms and spatial filters.

Owner: Ahmed Ashraf (Enhancement Engineer)
"""

import cv2
import numpy as np


def negative_transform_np(image: np.ndarray) -> np.ndarray:
    """Invert grayscale pixel intensities using NumPy."""
    return (255 - image).astype(np.uint8)


def log_transform_np(image: np.ndarray) -> np.ndarray:
    """Apply logarithmic intensity transformation using NumPy."""
    img_float = image.astype(np.float32)
    max_val = np.max(img_float)
    if max_val == 0:
        return image.copy()
    c = 255.0 / np.log(1.0 + max_val)
    transformed = c * np.log(1.0 + img_float)
    return np.clip(transformed, 0, 255).astype(np.uint8)


def gamma_correction_np(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Apply power-law (gamma) transformation using NumPy."""
    normalized = image.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma) * 255.0
    return np.clip(corrected, 0, 255).astype(np.uint8)


def contrast_stretching_np(image: np.ndarray) -> np.ndarray:
    """Stretch image intensities to full [0, 255] range using NumPy."""
    img_float = image.astype(np.float32)
    min_val = np.min(img_float)
    max_val = np.max(img_float)
    if max_val - min_val == 0:
        return image.copy()
    stretched = (img_float - min_val) * (255.0 / (max_val - min_val))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def histogram_equalization_np(image: np.ndarray) -> np.ndarray:
    """Compute global histogram equalization from scratch in NumPy."""
    hist, _ = np.histogram(image.flatten(), bins=256, range=(0, 256))
    cdf = hist.cumsum()
    cdf_masked = np.ma.masked_equal(cdf, 0)
    cdf_min = cdf_masked.min()
    lut = (cdf_masked - cdf_min) * 255.0 / (image.size - cdf_min)
    lut = np.ma.filled(lut, 0).astype(np.uint8)
    return lut[image]


def histogram_np(image: np.ndarray) -> np.ndarray:
    """Count how many pixels have each gray value 0..255 (NumPy version of cv2.calcHist).

    np.bincount counts how many times each whole number appears;
    minlength=256 makes sure there is a box for every value, even if it never appears.
    """
    counts = np.bincount(image.ravel(), minlength=256)
    return counts


def quarter_means_np(image: np.ndarray) -> dict:
    """Average brightness of the four quarters of the image.

    A big difference between quarters means the lighting is uneven,
    so one fixed threshold cannot work for the whole image.
    """
    height, width = image.shape
    middle_row = height // 2
    middle_col = width // 2

    means = {
        "top_left": float(image[:middle_row, :middle_col].mean()),
        "top_right": float(image[:middle_row, middle_col:].mean()),
        "bottom_left": float(image[middle_row:, :middle_col].mean()),
        "bottom_right": float(image[middle_row:, middle_col:].mean()),
    }
    return means



def mean_filter_np(image: np.ndarray, size: int = 3) -> np.ndarray:
    """Average of the size x size neighbours of every pixel (NumPy version of cv2.blur).

    The image is padded by repeating its edge pixels (like cv2.BORDER_REPLICATE),
    then the size x size shifted copies are added up and divided by size * size.
    """
    half = size // 2
    padded = np.pad(image.astype(np.float64), half, mode="edge")
    height, width = image.shape

    total = np.zeros((height, width))
    for dy in range(size):
        for dx in range(size):
            total = total + padded[dy : dy + height, dx : dx + width]

    mean = total / (size * size)
    return np.clip(np.round(mean), 0, 255).astype(np.uint8)

def median_filter_np(image: np.ndarray, size: int = 3) -> np.ndarray:
    """Middle value of the size x size neighbours of every pixel (NumPy cv2.medianBlur).

    The shifted copies are stacked on top of each other, so every pixel has a column of
    size * size neighbours, and np.median picks the middle one of each column.
    """
    half = size // 2
    padded = np.pad(image, half, mode="edge")
    height, width = image.shape

    neighbours = []
    for dy in range(size):
        for dx in range(size):
            neighbours.append(padded[dy : dy + height, dx : dx + width])

    stack = np.stack(neighbours)
    return np.median(stack, axis=0).astype(np.uint8)


def gaussian_filter(image: np.ndarray, size: int = 3) -> np.ndarray:
    """Gaussian smoothing with OpenCV; sigma is worked out from the kernel size."""
    return cv2.GaussianBlur(image, (size, size), 0, borderType=cv2.BORDER_REPLICATE)


def laplacian_sharpen(image: np.ndarray) -> np.ndarray:
    """Sharpen with the Laplacian (Lecture 4): g = f - laplacian(f).

    The kernel [[0, 1, 0], [1, -4, 1], [0, 1, 0]] has a negative centre, so the Laplacian is
    subtracted. Edges and thin lines (like cracks) get stronger, flat areas stay the same.
    """
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    f = image.astype(np.float64)
    laplacian = cv2.filter2D(f, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    sharp = f - laplacian
    return np.clip(sharp, 0, 255).astype(np.uint8)


def gradient_sharpen(image: np.ndarray, weight: float = 0.5) -> np.ndarray:
    """Sharpen with the gradient (Lecture 4): g = f + weight * |gradient of f|.

    The gradient magnitude comes from the two Sobel masks; it is large on edges only.
    """
    f = image.astype(np.float64)
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    magnitude = np.sqrt(gx * gx + gy * gy)
    sharp = f + weight * magnitude
    return np.clip(sharp, 0, 255).astype(np.uint8)
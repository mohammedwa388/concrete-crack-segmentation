"""Check the convolution and the edge detectors by hand and against OpenCV.

Run with:  python tests/test_edges.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import segmentation

RNG = np.random.default_rng(0)
RANDOM_IMAGE = RNG.integers(0, 256, size=(60, 80), dtype=np.uint8)

# A vertical step edge worked by hand: columns 0-2 are 0, columns 3-4 are 10.
STEP = np.zeros((5, 5), dtype=np.uint8)
STEP[:, 3:] = 10


def test_convolve_matches_opencv():
    kernel = RNG.normal(size=(5, 5))
    ours = segmentation.convolve_np(RANDOM_IMAGE, kernel)
    theirs = cv2.filter2D(RANDOM_IMAGE.astype(np.float64), -1, kernel,
                          borderType=cv2.BORDER_REPLICATE)
    assert np.allclose(ours, theirs)


def test_sobel_matches_opencv():
    f = RANDOM_IMAGE.astype(np.float64)
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    assert np.allclose(segmentation.sobel_edges(RANDOM_IMAGE), np.sqrt(gx * gx + gy * gy))


def test_prewitt_and_sobel_by_hand():
    # On the middle row, next to the step: Prewitt = 3 x 10 = 30, Sobel = (1 + 2 + 1) x 10 = 40
    assert list(segmentation.prewitt_edges(STEP)[2]) == [0, 0, 30, 30, 0]
    assert list(segmentation.sobel_edges(STEP)[2]) == [0, 0, 40, 40, 0]


def test_laplacian_matches_opencv():
    f = RANDOM_IMAGE.astype(np.float64)
    theirs = cv2.Laplacian(f, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REPLICATE)
    assert np.allclose(segmentation.laplacian_edges(RANDOM_IMAGE), np.abs(theirs))


def test_strongest_pixels_keeps_the_right_share():
    mask = segmentation.strongest_pixels(RANDOM_IMAGE.astype(np.float64), percent=10)
    share = mask.mean() * 100
    assert 9 <= share <= 11


if __name__ == "__main__":
    tests = [test_convolve_matches_opencv, test_sobel_matches_opencv,
             test_prewitt_and_sobel_by_hand, test_laplacian_matches_opencv,
             test_strongest_pixels_keeps_the_right_share]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")
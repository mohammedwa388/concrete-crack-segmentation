
"""Check the smoothing and sharpening filters by hand and against OpenCV.

Run with: python tests/test_filters.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import enhancement


def test_mean_by_hand():
    # The centre pixel of this 3 x 3 image: (1+2+3+4+5+6+7+8+9) / 9 = 5
    image = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.uint8)
    result = enhancement.mean_filter_np(image, 3)
    assert result[1, 1] == 5


def test_mean_matches_opencv():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(60, 80), dtype=np.uint8)
    for size in [3, 5, 7]:
        ours = enhancement.mean_filter_np(image, size)
        theirs = cv2.blur(image, (size, size), borderType=cv2.BORDER_REPLICATE)
        biggest_difference = np.abs(ours.astype(int) - theirs.astype(int)).max()
        assert biggest_difference <= 1


def test_median_by_hand():
    # One white speck (255) in a dark 3 x 3 patch: the median throws it away.
    image = np.array([[10, 10, 10], [10, 255, 10], [10, 10, 10]], dtype=np.uint8)
    result = enhancement.median_filter_np(image, 3)
    assert result[1, 1] == 10


def test_median_matches_opencv():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(60, 80), dtype=np.uint8)
    for size in [3, 5, 7]:
        ours = enhancement.median_filter_np(image, size)
        theirs = cv2.medianBlur(image, size)
        assert np.array_equal(ours, theirs)


def test_sharpening_keeps_flat_areas():
    flat = np.full((5, 5), 100, dtype=np.uint8)
    assert np.array_equal(enhancement.laplacian_sharpen(flat), flat)
    assert np.array_equal(enhancement.gradient_sharpen(flat), flat)


def test_laplacian_makes_a_dark_line_darker():
    # A dark vertical line (50) on a gray wall (100): after sharpening the line is darker.
    image = np.full((5, 5), 100, dtype=np.uint8)
    image[:, 2] = 50
    result = enhancement.laplacian_sharpen(image)
    assert result[2, 2] < 50


if __name__ == "__main__":
    tests = [test_mean_by_hand, test_mean_matches_opencv, test_median_by_hand,
             test_median_matches_opencv, test_sharpening_keeps_flat_areas,
             test_laplacian_makes_a_dark_line_darker]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")

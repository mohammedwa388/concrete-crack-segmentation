"""Check the thresholds by hand and against OpenCV.

Run with:  python tests/test_segmentation.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import segmentation

# 3 x 3 example worked by hand: values below 127 become 1.
SMALL = np.array([
    [100, 150, 200],
    [126, 127, 128],
    [0, 255, 90],
], dtype=np.uint8)

SMALL_EXPECTED = np.array([
    [1, 0, 0],
    [1, 0, 0],
    [1, 0, 1],
], dtype=np.uint8)


def test_fixed_threshold():
    result = segmentation.fixed_threshold(SMALL, 127)
    assert np.array_equal(result, SMALL_EXPECTED)


def test_otsu_two_groups():
    # Half the pixels are 50, half are 200: any t from 50 to 199 splits them,
    # and Otsu returns the first one, 50.
    image = np.array([[50, 50], [200, 200]], dtype=np.uint8)
    assert segmentation.otsu_threshold_value(image) == 50


def test_otsu_matches_opencv():
    rng = np.random.default_rng(0)
    for _ in range(5):
        image = rng.integers(0, 256, size=(60, 80), dtype=np.uint8)
        ours = segmentation.otsu_threshold_value(image)
        theirs, _ = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        assert ours == int(theirs)


def test_otsu_mask_matches_opencv():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(60, 80), dtype=np.uint8)
    ours = segmentation.otsu_threshold(image)
    _, theirs = cv2.threshold(image, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    assert np.array_equal(ours, theirs)


if __name__ == "__main__":
    tests = [test_fixed_threshold, test_otsu_two_groups, test_otsu_matches_opencv,
             test_otsu_mask_matches_opencv]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")
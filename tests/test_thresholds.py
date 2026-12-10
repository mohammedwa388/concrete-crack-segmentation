"""Check the adaptive threshold by hand and against OpenCV.

Run with:  python tests/test_thresholds.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import segmentation


def test_adaptive_matches_opencv():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(60, 80), dtype=np.uint8)
    for block_size, c in [(3, 2), (15, 5), (31, 10)]:
        ours = segmentation.adaptive_threshold(image, block_size, c)
        theirs = cv2.adaptiveThreshold(image, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                                       cv2.THRESH_BINARY_INV, block_size, c)
        assert np.array_equal(ours, theirs)


def test_adaptive_ignores_uneven_light():
    # The light fades from 150 on the left to 82 on the right (4 gray levels per column),
    # with one crack pixel 40 levels darker than its column on each side.
    # A fixed threshold of 127 marks the whole dark side; adaptive finds just the cracks.
    image = np.zeros((9, 18), dtype=np.uint8)
    for col in range(18):
        image[:, col] = 150 - 4 * col
    image[4, 3] = image[4, 3] - 40
    image[4, 14] = image[4, 14] - 40
    mask = segmentation.adaptive_threshold(image, block_size=5, c=10)
    assert mask[4, 3] == 1 and mask[4, 14] == 1
    assert mask.sum() == 2
    assert segmentation.fixed_threshold(image, 127).sum() > 2


if __name__ == "__main__":
    tests = [test_adaptive_matches_opencv, test_adaptive_ignores_uneven_light]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")
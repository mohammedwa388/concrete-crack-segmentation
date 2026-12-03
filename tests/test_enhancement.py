

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import enhancement


def test_histogram_by_hand():
    image = np.array([[10, 10, 200], [10, 255, 200]], dtype=np.uint8)
    counts = enhancement.histogram_np(image)

    assert len(counts) == 256
    assert counts[10] == 3
    assert counts[200] == 2
    assert counts[255] == 1
    assert counts.sum() == 6


def test_histogram_matches_opencv():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(60, 80), dtype=np.uint8)

    ours = enhancement.histogram_np(image)
    theirs = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel().astype(np.int64)

    assert np.array_equal(ours, theirs)


def test_quarter_means_by_hand():
    image = np.array([
        [10, 10, 20, 20],
        [10, 10, 20, 20],
        [30, 30, 40, 40],
        [30, 30, 40, 40],
    ], dtype=np.uint8)

    means = enhancement.quarter_means_np(image)

    assert means["top_left"] == 10
    assert means["top_right"] == 20
    assert means["bottom_left"] == 30
    assert means["bottom_right"] == 40


if __name__ == "__main__":
    tests = [
        test_histogram_by_hand,
        test_histogram_matches_opencv,
        test_quarter_means_by_hand
    ]

    for test in tests:
        test()
        print("passed:", test.__name__)

    print("All", len(tests), "tests passed")
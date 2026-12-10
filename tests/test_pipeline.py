"""Check Ahmed's point transformations (by hand and against OpenCV) and Pipeline A.

Run with:  python tests/test_pipeline.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import enhancement
import pipeline

RNG = np.random.default_rng(0)
RANDOM_IMAGE = RNG.integers(30, 220, size=(60, 80), dtype=np.uint8)


def test_negative_by_hand():
    image = np.array([[0, 200, 255]], dtype=np.uint8)
    assert list(enhancement.negative_transform_np(image)[0]) == [255, 55, 0]


def test_gamma_one_changes_nothing():
    assert np.array_equal(enhancement.gamma_correction_np(RANDOM_IMAGE, 1.0), RANDOM_IMAGE)


def test_log_keeps_black_and_white():
    image = np.array([[0, 255]], dtype=np.uint8)
    assert list(enhancement.log_transform_np(image)[0]) == [0, 255]


def test_contrast_stretching_by_hand():
    # 50..200 is stretched to 0..255: 100 -> (100-50) * 255/150 = 85, 150 -> 170
    image = np.array([[50, 100], [150, 200]], dtype=np.uint8)
    expected = np.array([[0, 85], [170, 255]], dtype=np.uint8)
    assert np.array_equal(enhancement.contrast_stretching_np(image), expected)


def test_equalization_close_to_opencv():
    ours = enhancement.histogram_equalization_np(RANDOM_IMAGE)
    theirs = cv2.equalizeHist(RANDOM_IMAGE)
    biggest_difference = np.abs(ours.astype(int) - theirs.astype(int)).max()
    assert biggest_difference <= 1      # ours cuts the decimals, OpenCV rounds them


def test_pipeline_a_gives_a_mask():
    for method in ["stretch", "equalize"]:
        mask = pipeline.pipeline_a(RANDOM_IMAGE, method, 50)
        assert mask.shape == RANDOM_IMAGE.shape
        assert set(np.unique(mask)) <= {0, 1}


if __name__ == "__main__":
    tests = [test_negative_by_hand, test_gamma_one_changes_nothing,
             test_log_keeps_black_and_white, test_contrast_stretching_by_hand,
             test_equalization_close_to_opencv, test_pipeline_a_gives_a_mask]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")
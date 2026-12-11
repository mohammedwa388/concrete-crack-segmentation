"""Check the morphology and measurement functions by hand and against OpenCV.

Run with:  python tests/test_morphology.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import morphology

RNG = np.random.default_rng(0)
RANDOM_MASK = (RNG.random((60, 80)) < 0.3).astype(np.uint8)


def test_erode_and_dilate_match_opencv():
    for shape in ["square", "cross", "disk"]:
        for size in [3, 5, 7]:
            element = morphology.structuring_element(shape, size)
            ours_erode = morphology.erode_np(RANDOM_MASK, element)
            ours_dilate = morphology.dilate_np(RANDOM_MASK, element)
            assert np.array_equal(ours_erode, cv2.erode(RANDOM_MASK, element))
            assert np.array_equal(ours_dilate, cv2.dilate(RANDOM_MASK, element))


def test_erode_and_dilate_by_hand():
    # One crack pixel in the middle of a 5 x 5 mask, 3 x 3 square element:
    # dilation grows it into a 3 x 3 block (9 pixels); erosion of that block gives it back.
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[2, 2] = 1
    element = morphology.structuring_element("square", 3)
    grown = morphology.dilate_np(mask, element)
    assert grown.sum() == 9
    assert np.array_equal(morphology.erode_np(grown, element), mask)


def test_closing_joins_a_broken_crack():
    # A horizontal crack with a 1-pixel gap: closing with a 3 x 3 square fills the gap.
    mask = np.zeros((5, 9), dtype=np.uint8)
    mask[2, 1:4] = 1
    mask[2, 5:8] = 1
    joined = morphology.closing(mask, morphology.structuring_element("square", 3))
    assert joined[2, 4] == 1


def test_opening_removes_a_speck():
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[3, 3] = 1
    assert morphology.opening(mask, morphology.structuring_element("square", 3)).sum() == 0


def test_fill_holes():
    # A 5 x 5 square of crack with one background pixel inside: the hole is filled.
    mask = np.zeros((7, 7), dtype=np.uint8)
    mask[1:6, 1:6] = 1
    mask[3, 3] = 0
    filled = morphology.fill_holes(mask)
    assert filled[3, 3] == 1
    assert filled.sum() == 25


def test_remove_small_objects():
    # A 2 x 2 blob (4 pixels) and a line of 4 pixels: min_area 4 keeps both, 5 removes both.
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[0:2, 0:2] = 1
    mask[5:9, 5] = 1
    assert morphology.remove_small_objects(mask, 4).sum() == 8
    assert morphology.remove_small_objects(mask, 5).sum() == 0


def test_measure_and_decide():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[0:2, 0:2] = 1
    mask[5:9, 5] = 1
    result = morphology.measure(mask)
    assert result["pieces"] == 2
    assert result["area_percent"] == 8.0              # 8 crack pixels out of 100
    assert result["box"] == (0, 0, 5, 8)
    assert morphology.decide(8.0) == "needs inspection"
    assert morphology.decide(0.2) == "no action"


if __name__ == "__main__":
    tests = [test_erode_and_dilate_match_opencv, test_erode_and_dilate_by_hand,
             test_closing_joins_a_broken_crack, test_opening_removes_a_speck, test_fill_holes,
             test_remove_small_objects, test_measure_and_decide]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")
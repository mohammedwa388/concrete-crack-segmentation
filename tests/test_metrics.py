"""Check every metric against small examples worked out by hand.

Run with:  python tests/test_metrics.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import metrics

# 5 x 5 example: the true crack is the middle column (5 pixels).
TRUTH = np.array([
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
], dtype=np.uint8)

# The prediction misses one crack pixel (row 3) and adds one wrong pixel (row 4).
# By hand: correct = 4, missed = 1, wrong = 1.
PREDICTED = np.array([
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 1, 1, 0],
    [0, 0, 1, 0, 0],
], dtype=np.uint8)

# 2 x 2 example for MSE and PSNR.
ORIGINAL = np.array([[100, 100], [100, 100]], dtype=np.uint8)
CLEANED = np.array([[110, 90], [100, 100]], dtype=np.uint8)


def test_iou():
    # 4 / (4 + 1 + 1) = 0.67
    assert round(metrics.iou(PREDICTED, TRUTH), 2) == 0.67


def test_iou_no_crack_anywhere():
    empty = np.zeros((5, 5), dtype=np.uint8)
    assert metrics.iou(empty, empty) == 1.0


def test_recall():
    # 4 / 5 = 0.80
    assert round(metrics.recall(PREDICTED, TRUTH), 2) == 0.80


def test_area():
    # 5 crack pixels out of 25 = 20 %, in both masks, so the area error is 0
    assert metrics.area_percent(TRUTH) == 20.0
    assert metrics.area_percent(PREDICTED) == 20.0
    assert metrics.area_error(PREDICTED, TRUTH) == 0.0


def test_mse():
    # differences 10, -10, 0, 0 -> squares 100, 100, 0, 0 -> mean 50
    assert metrics.mse(ORIGINAL, CLEANED) == 50.0


def test_psnr():
    # 10 * log10(255 * 255 / 50) = 31.14
    assert round(metrics.psnr(ORIGINAL, CLEANED), 2) == 31.14
    assert metrics.psnr(ORIGINAL, ORIGINAL) == float("inf")


if __name__ == "__main__":
    tests = [test_iou, test_iou_no_crack_anywhere, test_recall, test_area, test_mse, test_psnr]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")
"""Check the restoration filters and the frequency filters.

Run with:  python tests/test_restoration_filters.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import frequency
import restoration

RNG = np.random.default_rng(0)
RANDOM_IMAGE = RNG.integers(0, 256, size=(60, 80), dtype=np.uint8)
FLAT = np.full((6, 6), 120, dtype=np.uint8)


def test_max_and_min_match_opencv():
    kernel = np.ones((3, 3), np.uint8)
    ours_max = restoration.max_filter_np(RANDOM_IMAGE, 3)
    ours_min = restoration.min_filter_np(RANDOM_IMAGE, 3)
    assert np.array_equal(ours_max, cv2.dilate(RANDOM_IMAGE, kernel))
    assert np.array_equal(ours_min, cv2.erode(RANDOM_IMAGE, kernel))


def test_alpha_trimmed_special_cases():
    # d = 0 drops nothing, so it is the mean; d = 8 keeps only the middle value, the median.
    mean = cv2.blur(RANDOM_IMAGE, (3, 3), borderType=cv2.BORDER_REPLICATE)
    assert np.array_equal(restoration.alpha_trimmed_mean_filter_np(RANDOM_IMAGE, 3, 0), mean)
    median = cv2.medianBlur(RANDOM_IMAGE, 3)
    assert np.array_equal(restoration.alpha_trimmed_mean_filter_np(RANDOM_IMAGE, 3, 8), median)


def test_filters_keep_a_flat_image():
    for f in [restoration.arithmetic_mean_filter, restoration.geometric_mean_filter_np,
              restoration.contraharmonic_mean_filter_np, restoration.median_filter,
              restoration.midpoint_filter, restoration.alpha_trimmed_mean_filter_np]:
        assert np.array_equal(f(FLAT), FLAT)


def test_geometric_mean_by_hand():
    # Neighbours of the centre: eight 9s and one 0. With the +1 trick:
    # exp(mean(log([10]*8 + [1]))) - 1 = 10 ** (8 / 9) - 1 = 6.74 -> 7
    image = np.full((3, 3), 9, dtype=np.uint8)
    image[1, 1] = 0
    assert restoration.geometric_mean_filter_np(image, 3)[1, 1] == 7


def test_contraharmonic_removes_pepper():
    # A black pepper dot (0) on a gray patch: with q = 1.5 it comes back close to gray.
    image = np.full((3, 3), 100, dtype=np.uint8)
    image[1, 1] = 0
    assert restoration.contraharmonic_mean_filter_np(image, 3, q=1.5)[1, 1] >= 99


def test_lowpass_values():
    shape = (6, 8)
    centre = (3, 4)
    assert frequency.distance_from_centre(shape)[centre] == 0
    assert frequency.ideal_lowpass(shape, 2)[3, 7] == 0          # distance 3 > 2
    assert frequency.butterworth_lowpass(shape, 2)[3, 6] == 0.5  # distance 2 = d0
    assert round(frequency.gaussian_lowpass(shape, 2)[3, 6], 4) == round(np.exp(-0.5), 4)
    assert frequency.highpass(frequency.ideal_lowpass(shape, 2))[centre] == 0


def test_apply_filter_with_all_ones_changes_nothing():
    ones = np.ones(RANDOM_IMAGE.shape)
    assert np.array_equal(frequency.apply_frequency_filter(RANDOM_IMAGE, ones), RANDOM_IMAGE)


if __name__ == "__main__":
    tests = [test_max_and_min_match_opencv, test_alpha_trimmed_special_cases,
             test_filters_keep_a_flat_image, test_geometric_mean_by_hand,
             test_contraharmonic_removes_pepper, test_lowpass_values,
             test_apply_filter_with_all_ones_changes_nothing]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")
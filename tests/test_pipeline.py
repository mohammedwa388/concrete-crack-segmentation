"""Check Ahmed's point transformations (by hand and against OpenCV) and Pipelines A, B, C.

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


def wall_with_crack():
    """A 60 x 80 wall that gets darker from left to right, with a dark crack in rows 29-31.

    The crack has a 1-pixel gap at column 40, and there are 3 dark specks (wall texture).
    Returns the image and the true crack mask (gap included).
    """
    columns = np.arange(80)
    image = np.tile(200 - columns, (60, 1))          # 200 on the left, 121 on the right
    truth = np.zeros((60, 80), dtype=np.uint8)
    truth[29:32, 10:70] = 1
    image[29:32, 10:70] = image[29:32, 10:70] - 70   # the crack: 3 rows, 70 darker
    image[29:32, 40] = image[29:32, 40] + 70         # the gap in the crack
    for row, col in [(8, 15), (50, 30), (12, 60)]:
        image[row, col] = image[row, col] - 70       # three one-pixel specks
    return image.astype(np.uint8), truth


def test_every_stage_option_runs():
    for method in ["none", "stretch", "equalize"]:
        assert pipeline.enhance_image(RANDOM_IMAGE, method).dtype == np.uint8
    for method in ["none", "median", "gaussian", "frequency"]:
        smoothed = pipeline.smooth_image(RANDOM_IMAGE, method)
        assert smoothed.shape == RANDOM_IMAGE.shape
        assert smoothed.dtype == np.uint8


def test_pipeline_b_finds_the_crack_on_uneven_light():
    image, truth = wall_with_crack()
    mask = pipeline.pipeline_b(image)
    found = (mask == 1) & (truth == 1)
    assert found.sum() >= 160      # the true crack has 180 pixels (3 of them are the gap)
    assert mask[:20].sum() == 0    # top rows: plain wall (the median removed the 2 specks)


def test_pipeline_c_cleans_the_mask():
    image, truth = wall_with_crack()
    mask_b = pipeline.pipeline_b(image, smooth="none")
    mask_c = pipeline.pipeline_c(image, smooth="none")
    pieces_b = cv2.connectedComponents(mask_b)[0] - 1
    pieces_c = cv2.connectedComponents(mask_c)[0] - 1
    assert pieces_b == 5           # 2 crack pieces (because of the gap) + 3 specks
    assert pieces_c == 1           # closing joined the crack, small groups were removed
    assert mask_c[30, 40] == 1     # the gap is now crack


if __name__ == "__main__":
    tests = [test_negative_by_hand, test_gamma_one_changes_nothing,
             test_log_keeps_black_and_white, test_contrast_stretching_by_hand,
             test_equalization_close_to_opencv, test_pipeline_a_gives_a_mask,
             test_every_stage_option_runs, test_pipeline_b_finds_the_crack_on_uneven_light,
             test_pipeline_c_cleans_the_mask]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")

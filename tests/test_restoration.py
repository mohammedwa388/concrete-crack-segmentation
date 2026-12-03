"""Check the noise function and the spectrum.

Run with:  python tests/test_restoration.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import frequency
import restoration

IMAGE = np.full((50, 50), 100, dtype=np.uint8)   # a flat gray image


def test_same_seed_same_noise():
    a = restoration.add_noise(IMAGE, "gaussian", 20, seed=7)
    b = restoration.add_noise(IMAGE, "gaussian", 20, seed=7)
    assert np.array_equal(a, b)


def test_gaussian_level_zero_changes_nothing():
    result = restoration.add_noise(IMAGE, "gaussian", 0)
    assert np.array_equal(result, IMAGE)


def test_salt_pepper_share():
    result = restoration.add_noise(IMAGE, "salt_pepper", 0.10, seed=1)
    changed = np.mean(result != 100)        # should be close to 10 %
    assert 0.07 < changed < 0.13
    assert set(np.unique(result)) <= {0, 100, 255}


def test_output_is_uint8():
    for kind in ["gaussian", "salt_pepper", "speckle", "poisson"]:
        result = restoration.add_noise(IMAGE, kind, 0.1)
        assert result.dtype == np.uint8
        assert result.shape == IMAGE.shape


def test_spectrum_of_flat_image():
    # A flat 4 x 4 image of 10s: the DFT has one value, 16 * 10 = 160, at the centre.
    flat = np.full((4, 4), 10, dtype=np.uint8)
    spec = frequency.spectrum(flat)
    assert round(spec[2, 2], 4) == round(np.log(1 + 160), 4)
    spec[2, 2] = 0
    assert np.allclose(spec, 0)


if __name__ == "__main__":
    tests = [test_same_seed_same_noise, test_gaussian_level_zero_changes_nothing,
             test_salt_pepper_share, test_output_is_uint8, test_spectrum_of_flat_image]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")
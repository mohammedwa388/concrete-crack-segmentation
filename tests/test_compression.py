"""Tests for src/compression.py. Run:  python tests/test_compression.py"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import compression


def test_hand_example():
    # rows 0 0 1 1 / 1 0 0 0  ->  one line 0 0 1 1 1 0 0 0  ->  runs 2, 3, 3
    mask = np.array([[0, 0, 1, 1], [1, 0, 0, 0]], dtype=np.uint8)
    first, runs, shape = compression.rle_encode(mask)
    assert first == 0
    assert list(runs) == [2, 3, 3]
    assert shape == (2, 4)


def test_decode_gives_back_the_same_mask():
    rng = np.random.default_rng(0)
    mask = (rng.random((50, 70)) > 0.9).astype(np.uint8)
    first, runs, shape = compression.rle_encode(mask)
    assert np.array_equal(compression.rle_decode(first, runs, shape), mask)


def test_mask_starting_with_crack():
    mask = np.array([[1, 1, 0], [0, 0, 1]], dtype=np.uint8)
    first, runs, shape = compression.rle_encode(mask)
    assert first == 1
    assert np.array_equal(compression.rle_decode(first, runs, shape), mask)


def test_empty_mask_compresses_a_lot():
    mask = np.zeros((100, 100), dtype=np.uint8)
    assert compression.compression_ratio(mask) > 1000


if __name__ == "__main__":
    test_hand_example()
    test_decode_gives_back_the_same_mask()
    test_mask_starting_with_crack()
    test_empty_mask_compresses_a_lot()
    print("All compression tests passed")

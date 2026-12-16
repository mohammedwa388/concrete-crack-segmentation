"""Check the evaluation module on two small images written to a temporary folder.

Run from the project folder:  python tests/test_evaluate.py
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate
import segmentation


def make_pair(folder, name, top):
    """Write a 40 x 40 bright wall with a dark 16 x 16 square, and its true mask."""
    image = np.full((40, 40), 200, dtype=np.uint8)
    image[top:top + 16, 8:24] = 50
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[top:top + 16, 8:24] = 255
    image_path = folder / (name + "_image.png")
    mask_path = folder / (name + "_mask.png")
    cv2.imwrite(str(image_path), image)
    cv2.imwrite(str(mask_path), mask)
    return image_path, mask_path


def test_perfect_method_scores_one():
    with tempfile.TemporaryDirectory() as folder:
        pairs = [make_pair(Path(folder), "a", 8), make_pair(Path(folder), "b", 16)]
        rows = evaluate.evaluate(pairs, segmentation.fixed_threshold)
    assert len(rows) == 2
    assert rows[0]["name"] == "a_image.png"
    for row in rows:
        assert row["iou"] == 1.0
        assert row["recall"] == 1.0
        assert row["area_error"] == 0.0


def test_summarize_and_worst():
    rows = [{"name": "x", "iou": 0.8, "recall": 1.0, "area_error": 2.0, "seconds": 0.1},
            {"name": "y", "iou": 0.2, "recall": 0.5, "area_error": 4.0, "seconds": 0.3},
            {"name": "z", "iou": 0.5, "recall": 0.0, "area_error": 0.0, "seconds": 0.2}]
    summary = evaluate.summarize(rows)
    assert abs(summary["iou_mean"] - 0.5) < 1e-9
    assert abs(summary["recall_mean"] - 0.5) < 1e-9
    assert abs(summary["area_error_mean"] - 2.0) < 1e-9
    assert abs(summary["seconds_mean"] - 0.2) < 1e-9
    names = []
    for row in evaluate.worst(rows, 2):
        names.append(row["name"])
    assert names == ["y", "z"]


if __name__ == "__main__":
    tests = [test_perfect_method_scores_one, test_summarize_and_worst]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")
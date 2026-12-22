"""Check the demo script: its stages give the same mask as Pipeline C with the same settings.

Run from the project folder:  python tests/test_run_pipeline.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pipeline
import run_pipeline

RANDOM_IMAGE = np.random.default_rng(0).integers(0, 256, (60, 80)).astype(np.uint8)


def test_config_has_every_setting():
    config = run_pipeline.load_config()
    names = ["enhance", "smooth", "smooth_size", "d0", "block_size", "c",
             "se_shape", "se_size", "min_area"]
    for name in names:
        assert name in config
    assert len(config) == len(names)


def test_stages_match_pipeline_c():
    config = run_pipeline.load_config()
    mask, times = run_pipeline.process(RANDOM_IMAGE, config)
    expected = pipeline.pipeline_c(RANDOM_IMAGE, config["enhance"], config["smooth"],
                                   config["smooth_size"], config["d0"], config["block_size"],
                                   config["c"], config["se_shape"], config["se_size"],
                                   config["min_area"])
    assert np.array_equal(mask, expected)
    assert len(times) == 4


if __name__ == "__main__":
    tests = [test_config_has_every_setting, test_stages_match_pipeline_c]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print("All", len(tests), "tests passed")

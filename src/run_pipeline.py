"""Run the final pipeline (Pipeline C) on one raw photo: the demo of the project.

Usage, from the project folder:
    python src/run_pipeline.py data/rgb/001.jpg
It prints the time of every stage, the crack measurements and the decision, and saves a
picture (photo, mask, crack drawn in red) to outputs/<name>_result.png.
The settings are read from configs/pipeline_c.json (chosen on the development set).
"""

import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

import morphology
import pipeline
import segmentation

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "pipeline_c.json"
OUTPUTS = ROOT / "outputs"


def load_config(path=CONFIG):
    """Read the pipeline settings from a JSON file and return them as a dictionary."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_image(path, scale=0.25):
    """Read a photo as grayscale and shrink it the same way data.load_pair does."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError("Could not read " + str(path))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def process(image, config):
    """Run the 4 stages of Pipeline C one by one and time each of them.

    Returns the 0/1 mask and a dictionary: stage name -> seconds.
    """
    times = {}
    start = time.time()
    enhanced = pipeline.enhance_image(image, config["enhance"])
    times["enhancement"] = time.time() - start

    start = time.time()
    smoothed = pipeline.smooth_image(enhanced, config["smooth"], config["smooth_size"],
                                     config["d0"])
    times["noise removal"] = time.time() - start

    start = time.time()
    mask = segmentation.adaptive_threshold(smoothed, config["block_size"], config["c"])
    times["threshold"] = time.time() - start

    start = time.time()
    mask = pipeline.clean_mask(mask, config["se_shape"], config["se_size"],
                               config["min_area"])
    times["clean-up"] = time.time() - start
    return mask, times
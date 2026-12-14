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
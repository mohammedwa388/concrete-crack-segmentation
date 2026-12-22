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


def save_result(image, mask, title, path):
    """Save 3 pictures side by side: the photo, the mask, and the crack drawn in red."""
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    overlay[mask == 1] = [255, 0, 0]
    pictures = [image, mask, overlay]
    titles = ["photo", "crack mask", title]
    plt.figure(figsize=(12, 5))
    for i in range(3):
        plt.subplot(1, 3, i + 1)
        if i == 2:
            plt.imshow(pictures[i])
        else:
            plt.imshow(pictures[i], cmap="gray")
        plt.title(titles[i])
        plt.axis("off")
    plt.savefig(path, dpi=80, bbox_inches="tight")
    plt.close()

def main():
    if len(sys.argv) < 2:
        print("Usage: python src/run_pipeline.py path/to/photo.jpg")
        return
    image_path = Path(sys.argv[1])
    config = load_config()
    image = load_image(image_path)
    mask, times = process(image, config)
    result = morphology.measure(mask)
    decision = morphology.decide(result["area_percent"])

    print("Photo:", image_path.name, " size after resizing:", image.shape)
    for stage in times:
        print("  " + stage.ljust(14), round(times[stage], 3), "s")
    print("  total".ljust(16), round(sum(times.values()), 3), "s")
    print("Crack pieces:", result["pieces"])
    print("Crack area:", round(result["area_percent"], 2), "%")
    print("Box around the crack (x0, y0, x1, y1):", result["box"])
    print("Decision:", decision)

    OUTPUTS.mkdir(exist_ok=True)
    out_path = OUTPUTS / (image_path.stem + "_result.png")
    title = decision + " (" + str(round(result["area_percent"], 2)) + " % crack)"
    save_result(image, mask, title, out_path)
    print("Picture saved:", out_path)


if __name__ == "__main__":
    main()

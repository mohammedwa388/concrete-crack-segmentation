"""Stage-by-stage pictures of one test image for each kind of failure of Pipeline C.

Kinds of failure (from experiments/findings_failures.md):
  032.jpg  thin or faint crack missed   (the most common failure, 11 of the 20 worst)
  236.jpg  inside of a wide crack missed
  084.jpg  false alarms on the wall (dark spots)
For each image it shows: photo, after enhancement, after noise removal, after the
adaptive threshold, after the clean-up, and the errors in colour
(green = crack found, red = crack missed, blue = false alarm).
Saves experiments/figures/failure_stages.png.
Run from the project folder:  python experiments/failure_stages.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import metrics
import pipeline
import segmentation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "figures" / "failure_stages.png"
with open(ROOT / "configs" / "pipeline_c.json", encoding="utf-8") as f:
    CONFIG = json.load(f)

EXAMPLES = [["032.jpg", "thin / faint crack missed"],
            ["236.jpg", "inside of a wide crack missed"],
            ["084.jpg", "false alarms (dark spots)"]]


def error_picture(predicted, truth):
    """Green = crack found, red = crack missed, blue = false alarm, black = wall."""
    picture = np.zeros(predicted.shape + (3,), dtype=np.uint8)
    picture[(predicted == 1) & (truth == 1)] = [0, 200, 0]
    picture[(predicted == 0) & (truth == 1)] = [255, 0, 0]
    picture[(predicted == 1) & (truth == 0)] = [0, 120, 255]
    return picture


pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs, seed=42)
paths = {}
for image_path, mask_path in test:
    paths[Path(image_path).name] = (image_path, mask_path)

titles = ["photo", "1 enhancement", "2 noise removal", "3 adaptive threshold",
          "4 clean-up", "errors"]
plt.figure(figsize=(18, 3.4 * len(EXAMPLES)))
for row, (name, kind) in enumerate(EXAMPLES):
    image, truth = data.load_pair(*paths[name])
    enhanced = pipeline.enhance_image(image, CONFIG["enhance"])
    smoothed = pipeline.smooth_image(enhanced, CONFIG["smooth"], CONFIG["smooth_size"],
                                     CONFIG["d0"])
    thresholded = segmentation.adaptive_threshold(smoothed, CONFIG["block_size"], CONFIG["c"])
    cleaned = pipeline.clean_mask(thresholded, CONFIG["se_shape"], CONFIG["se_size"],
                                  CONFIG["min_area"])
    pictures = [image, enhanced, smoothed, thresholded, cleaned,
                error_picture(cleaned, truth)]
    for col in range(6):
        plt.subplot(len(EXAMPLES), 6, row * 6 + col + 1)
        if col == 5:
            plt.imshow(pictures[col])
        else:
            plt.imshow(pictures[col], cmap="gray")
        if col == 0:
            plt.title(name + ": " + kind, fontsize=9)
        elif col == 5:
            plt.title("errors, IoU " + str(round(metrics.iou(cleaned, truth), 3)), fontsize=9)
        else:
            plt.title(titles[col], fontsize=9)
        plt.axis("off")
    print(name, kind, "IoU", round(metrics.iou(cleaned, truth), 3))
plt.tight_layout()
plt.savefig(OUT, dpi=80)
print("Saved", OUT.relative_to(ROOT))


"""Noise-removal study inside Pipeline B on the development set.

One thing changes at a time (Pipeline B default: stretch, median 3 x 3, adaptive 31 / 30):
  rows 1-3: median 3 x 3, no noise removal (ablation), Gaussian 3 x 3 (spatial)
  rows 4-6: Gaussian low-pass in the frequency domain with D0 = 30, 60, 90
The mean IoU and recall of every setting are printed and added to experiments/log.csv,
and a figure shows the mask of every setting on the first development image.
Run from the project folder: python experiments/smoothing_ablation.py
(Only Mohamed commits experiments/log.csv; do not add it to your commits.)
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import experiment_log
import metrics
import pipeline

AUTHOR = "Ahmed Ashraf"
SPLIT_SEED = 42
FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

# Every setting: [noise removal, D0]
SETTINGS = [
    ["median", None],
    ["none", None],
    ["gaussian", None],
    ["frequency", 30],
    ["frequency", 60],
    ["frequency", 90],
]


def apply_setting(setting, image):
    """Run Pipeline B on one image with one setting and return the 0/1 mask."""
    smooth, d0 = setting
    if smooth == "frequency":
        return pipeline.pipeline_b(image, smooth="frequency", d0=d0)
    return pipeline.pipeline_b(image, smooth=smooth, smooth_size=3)


pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs, seed=SPLIT_SEED)
print("Development images:", len(dev))

iou_lists = []
recall_lists = []
seconds = []

for setting in SETTINGS:
    iou_lists.append([])
    recall_lists.append([])
    seconds.append(0.0)

for number, (image_path, mask_path) in enumerate(dev, start=1):
    image, truth = data.load_pair(image_path, mask_path)

    for i, setting in enumerate(SETTINGS):
        start = time.time()
        predicted = apply_setting(setting, image)
        seconds[i] = seconds[i] + (time.time() - start)
        iou_lists[i].append(metrics.iou(predicted, truth))
        recall_lists[i].append(metrics.recall(predicted, truth))

    if number % 50 == 0:
        print("  done", number, "images")

print()
print("run  noise removal  D0    IoU     std     recall")

for i, setting in enumerate(SETTINGS):
    smooth, d0 = setting
    iou_mean = float(np.mean(iou_lists[i]))
    iou_std = float(np.std(iou_lists[i]))
    recall_mean = float(np.mean(recall_lists[i]))

    if smooth == "frequency":
        params = "D0=" + str(d0) + " block=31 c=30"
    else:
        params = "size=3 block=31 c=30"

    run_id = experiment_log.log_run(
        AUTHOR, "B", "noise removal", smooth, params,
        SPLIT_SEED, seconds[i] / len(dev),
        iou_mean, iou_std, recall_mean
    )

    print(str(run_id).rjust(3), " ", smooth.ljust(14), str(d0).ljust(5),
          round(iou_mean, 3), " ", round(iou_std, 3), " ", round(recall_mean, 3))

print()
print("Every row was added to experiments/log.csv")

# Figure: the mask of every setting on the first development image
image, truth = data.load_pair(dev[0][0], dev[0][1])

plt.figure(figsize=(21, 5))
plt.subplot(1, 7, 1)
plt.imshow(truth, cmap="gray")
plt.title("true crack (" + dev[0][0].name + ")")
plt.axis("off")

for i, setting in enumerate(SETTINGS):
    mask = apply_setting(setting, image)

    if setting[0] == "frequency":
        name = "frequency D0=" + str(setting[1])
    else:
        name = setting[0]

    plt.subplot(1, 7, i + 2)
    plt.imshow(mask, cmap="gray")
    plt.title(name + " (IoU " + str(round(metrics.iou(mask, truth), 3)) + ")")
    plt.axis("off")

plt.savefig(FIGURES / "smoothing_ablation.png", dpi=80, bbox_inches="tight")
print("Figure saved: experiments/figures/smoothing_ablation.png")


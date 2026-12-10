"""Threshold-method study on the development set (ablation: global vs Otsu vs adaptive).

Every image is first contrast-stretched and median-filtered (3 x 3). Then each threshold
setting is applied, and the mean IoU and recall are printed and added to experiments/log.csv.
A figure shows the mask of every setting on the first development image.
Run from the project folder:  python experiments/threshold_study.py
(Only Mohamed commits experiments/log.csv; do not add it to your commits.)
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import enhancement
import experiment_log
import metrics
import segmentation

AUTHOR = "Yahia"
SPLIT_SEED = 42
FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

# Every setting: [method, block size, c]   (block size and c are only used by "adaptive")
SETTINGS = [
    ["global", None, None],
    ["otsu", None, None],
    ["adaptive", 31, 30],
    ["adaptive", 15, 30],
    ["adaptive", 61, 30],
    ["adaptive", 31, 20],
    ["adaptive", 31, 40],
]


def apply_setting(setting, image):
    """Threshold one prepared image with one setting and return the 0/1 mask."""
    method, block_size, c = setting
    if method == "global":
        return segmentation.fixed_threshold(image, 100)
    if method == "otsu":
        return segmentation.otsu_threshold(image)
    return segmentation.adaptive_threshold(image, block_size, c)


pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs, seed=SPLIT_SEED)   # the test set is NOT used here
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
    prepared = enhancement.median_filter_np(enhancement.contrast_stretching_np(image), 3)
    for i, setting in enumerate(SETTINGS):
        start = time.time()
        predicted = apply_setting(setting, prepared)
        seconds[i] = seconds[i] + (time.time() - start)
        iou_lists[i].append(metrics.iou(predicted, truth))
        recall_lists[i].append(metrics.recall(predicted, truth))
    if number % 50 == 0:
        print("  done", number, "images")

print()
print("run  method     block  c     IoU     std     recall")
for i, setting in enumerate(SETTINGS):
    method, block_size, c = setting
    iou_mean = float(np.mean(iou_lists[i]))
    iou_std = float(np.std(iou_lists[i]))
    recall_mean = float(np.mean(recall_lists[i]))
    if method == "global":
        params = "threshold=100"
    elif method == "otsu":
        params = "-"
    else:
        params = "block=" + str(block_size) + " c=" + str(c)
    run_id = experiment_log.log_run(AUTHOR, "threshold study", "segmentation", method, params,
                                    SPLIT_SEED, seconds[i] / len(dev),
                                    iou_mean, iou_std, recall_mean)
    print(str(run_id).rjust(3), " ", method.ljust(10), str(block_size).ljust(6),
          str(c).ljust(5), round(iou_mean, 3), " ", round(iou_std, 3), " ",
          round(recall_mean, 3))
print()
print("Every row was added to experiments/log.csv")

# Figure: the mask of every setting on the first development image
image, truth = data.load_pair(dev[0][0], dev[0][1])
prepared = enhancement.median_filter_np(enhancement.contrast_stretching_np(image), 3)
plt.figure(figsize=(24, 5))
plt.subplot(1, 8, 1)
plt.imshow(truth, cmap="gray")
plt.title("true crack (" + dev[0][0].name + ")")
plt.axis("off")
for i, setting in enumerate(SETTINGS):
    mask = apply_setting(setting, prepared)
    if setting[0] == "adaptive":
        name = "adaptive " + str(setting[1]) + " / " + str(setting[2])
    else:
        name = setting[0]
    plt.subplot(1, 8, i + 2)
    plt.imshow(mask, cmap="gray")
    plt.title(name + " (IoU " + str(round(metrics.iou(mask, truth), 3)) + ")")
    plt.axis("off")
plt.savefig(FIGURES / "threshold_study.png", dpi=80, bbox_inches="tight")
print("Figure saved: experiments/figures/threshold_study.png")
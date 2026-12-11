"""Morphology study on the development set (Pipeline C clean-up + ablations).

Pipeline B makes one mask per image. Then every clean-up setting below is applied to that
mask, and the mean IoU and recall are printed and added to experiments/log.csv.
One thing changes at a time (the default is square 5, min_area 30, all 3 steps on):
  rows 1-4:  no clean-up at all (= Pipeline B), then the 3 element shapes at size 5
  rows 5-6:  element size 3 and 7
  rows 7-8:  min_area 10 and 60
  rows 9-11: Pipeline C without one of its 3 steps (ablation)
It also saves a figure of every clean-up step on the first development image.
Run from the project folder:  python experiments/morphology_study.py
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
import morphology
import pipeline

AUTHOR = "Mohamed Waly"
SPLIT_SEED = 42
FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

# Every setting: [name, element shape, element size, closing?, fill holes?, min_area]
# (min_area 0 means: do not remove small groups)
SETTINGS = [
    ["no clean-up (B)", None, None, False, False, 0],
    ["square 5", "square", 5, True, True, 30],
    ["cross 5", "cross", 5, True, True, 30],
    ["disk 5", "disk", 5, True, True, 30],
    ["square 3", "square", 3, True, True, 30],
    ["square 7", "square", 7, True, True, 30],
    ["min_area 10", "square", 5, True, True, 10],
    ["min_area 60", "square", 5, True, True, 60],
    ["no closing", "square", 5, False, True, 30],
    ["no hole filling", "square", 5, True, False, 30],
    ["no removal", "square", 5, True, True, 0],
]


def apply_setting(setting, mask):
    """Apply one clean-up setting to a 0/1 mask from Pipeline B."""
    name, shape, size, use_closing, use_filling, min_area = setting
    if use_closing:
        element = morphology.structuring_element(shape, size)
        mask = morphology.closing(mask, element)
    if use_filling:
        mask = morphology.fill_holes(mask)
    if min_area > 0:
        mask = morphology.remove_small_objects(mask, min_area)
    return mask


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
    start = time.time()
    mask_b = pipeline.pipeline_b(image)
    seconds_b = time.time() - start
    for i, setting in enumerate(SETTINGS):
        start = time.time()
        predicted = apply_setting(setting, mask_b)
        seconds[i] = seconds[i] + seconds_b + (time.time() - start)
        iou_lists[i].append(metrics.iou(predicted, truth))
        recall_lists[i].append(metrics.recall(predicted, truth))
    if number % 50 == 0:
        print("  done", number, "images")

print()
print("run  setting            IoU     std     recall")
for i, setting in enumerate(SETTINGS):
    name, shape, size, use_closing, use_filling, min_area = setting
    iou_mean = float(np.mean(iou_lists[i]))
    iou_std = float(np.std(iou_lists[i]))
    recall_mean = float(np.mean(recall_lists[i]))
    if shape is None:
        pipeline_name = "B"
        params = "-"
    else:
        pipeline_name = "C"
        params = ("shape=" + shape + " size=" + str(size) + " closing=" + str(use_closing)
                  + " fill=" + str(use_filling) + " min_area=" + str(min_area))
    run_id = experiment_log.log_run(AUTHOR, pipeline_name, "morphology", name, params,
                                    SPLIT_SEED, seconds[i] / len(dev),
                                    iou_mean, iou_std, recall_mean)
    print(str(run_id).rjust(3), " ", name.ljust(18), round(iou_mean, 3), " ",
          round(iou_std, 3), " ", round(recall_mean, 3))
print()
print("Every row was added to experiments/log.csv")

# Figure: every clean-up step on the first development image
image, truth = data.load_pair(dev[0][0], dev[0][1])
mask_b = pipeline.pipeline_b(image)
element = morphology.structuring_element("square", 5)
after_closing = morphology.closing(mask_b, element)
after_filling = morphology.fill_holes(after_closing)
after_removal = morphology.remove_small_objects(after_filling, 30)
pictures = [image, truth, mask_b, after_closing, after_filling, after_removal]
titles = ["image (" + dev[0][0].name + ")", "true crack",
          "Pipeline B (IoU " + str(round(metrics.iou(mask_b, truth), 3)) + ")",
          "1) closing", "2) fill holes",
          "3) remove small = C (IoU " + str(round(metrics.iou(after_removal, truth), 3)) + ")"]

plt.figure(figsize=(18, 5))
for i in range(6):
    plt.subplot(1, 6, i + 1)
    plt.imshow(pictures[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")
plt.savefig(FIGURES / "morphology_steps.png", dpi=80, bbox_inches="tight")
print("Figure saved: experiments/figures/morphology_steps.png")

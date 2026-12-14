"""Final tuning: put the best setting of every stage together (development set only).

Every earlier study changed one thing at a time, starting from the same Pipeline B
(contrast stretching, median 3 x 3, adaptive threshold block 31 / c 30). Here the winners
are combined step by step, and the values that were at the edge of their range are tried
one step further:
  rows 1-2:  Pipeline B as before, then with the frequency filter D0 = 90 (best noise removal)
  rows 3-5:  adaptive block 61 (best in the threshold study), then 91 and 121
  rows 6-8:  D0 120, c 25 and c 35, with block 91 (the best of rows 3-5)
  rows 9-11: Pipeline C on top: square 7 + min_area 60 (best morphology),
             then square 9, then min_area 100
The mean IoU and recall of every row are printed and added to experiments/log.csv, and a
bar chart shows how the mean IoU grows from row to row.
Run from the project folder:  python experiments/final_tuning.py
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

AUTHOR = "Yahia"
SPLIT_SEED = 42
FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

# Every setting: [name, pipeline, D0, block, c, element size, min_area]
# The enhancement is always contrast stretching. D0 None means the median 3 x 3 instead of
# the frequency filter. Element size and min_area are only used by Pipeline C.
SETTINGS = [
    ["B as before", "B", None, 31, 30, None, None],
    ["B + D0 90", "B", 90, 31, 30, None, None],
    ["block 61", "B", 90, 61, 30, None, None],
    ["block 91", "B", 90, 91, 30, None, None],
    ["block 121", "B", 90, 121, 30, None, None],
    ["D0 120", "B", 120, 91, 30, None, None],
    ["c 25", "B", 90, 91, 25, None, None],
    ["c 35", "B", 90, 91, 35, None, None],
    ["C square 7, 60", "C", 90, 91, 30, 7, 60],
    ["C square 9, 60", "C", 90, 91, 30, 9, 60],
    ["C square 7, 100", "C", 90, 91, 30, 7, 100],
]


def apply_setting(setting, image):
    """Run Pipeline B or C on one image with one setting and return the 0/1 mask."""
    name, pipeline_name, d0, block, c, size, min_area = setting
    if d0 is None:
        smooth = "median"
        d0 = 60                       # not used by the median, any number is fine
    else:
        smooth = "frequency"
    if pipeline_name == "B":
        return pipeline.pipeline_b(image, "stretch", smooth, 3, d0, block, c)
    return pipeline.pipeline_c(image, "stretch", smooth, 3, d0, block, c,
                               "square", size, min_area)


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
    for i, setting in enumerate(SETTINGS):
        start = time.time()
        predicted = apply_setting(setting, image)
        seconds[i] = seconds[i] + (time.time() - start)
        iou_lists[i].append(metrics.iou(predicted, truth))
        recall_lists[i].append(metrics.recall(predicted, truth))
    if number % 50 == 0:
        print("  done", number, "images")

print()
print("run  setting            IoU     std     recall")
names = []
means = []
for i, setting in enumerate(SETTINGS):
    name, pipeline_name, d0, block, c, size, min_area = setting
    iou_mean = float(np.mean(iou_lists[i]))
    iou_std = float(np.std(iou_lists[i]))
    recall_mean = float(np.mean(recall_lists[i]))
    params = "D0=" + str(d0) + " block=" + str(block) + " c=" + str(c)
    if pipeline_name == "C":
        params = params + " square=" + str(size) + " min_area=" + str(min_area)
    run_id = experiment_log.log_run(AUTHOR, pipeline_name, "final tuning", name, params,
                                    SPLIT_SEED, seconds[i] / len(dev),
                                    iou_mean, iou_std, recall_mean)
    print(str(run_id).rjust(3), " ", name.ljust(18), round(iou_mean, 3), " ",
          round(iou_std, 3), " ", round(recall_mean, 3))
    names.append(name)
    means.append(iou_mean)
print()
print("Every row was added to experiments/log.csv")

# Figure: mean IoU of every row, with the trivial baseline as a dashed line
plt.figure(figsize=(9, 5))
plt.barh(names[::-1], means[::-1], color="steelblue")
plt.axvline(0.449, color="gray", linestyle="--", label="trivial baseline (0.449)")
plt.xlim(0.4, 0.7)
plt.xlabel("mean IoU on the 321 development images")
plt.legend(loc="upper right")
plt.savefig(FIGURES / "final_tuning.png", dpi=80, bbox_inches="tight")
print("Figure saved: experiments/figures/final_tuning.png")
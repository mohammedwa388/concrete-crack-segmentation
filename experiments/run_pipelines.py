"""Run the baselines and every Pipeline A setting on the development set, print a table and
add one row per setting to experiments/log.csv.

Pipeline A is tuned one factor at a time: the enhancement method, then the threshold.
Run from the project folder:  python experiments/run_pipelines.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import experiment_log
import metrics
import pipeline

AUTHOR = "Mohamed Waly"
SPLIT_SEED = 42

# Every setting: [pipeline name, method, threshold]
SETTINGS = [
    ["trivial baseline", "fixed threshold", 127],
    ["simple baseline", "otsu + 3x3 opening", None],
    ["A", "stretch", 80],
    ["A", "stretch", 100],
    ["A", "stretch", 120],
    ["A", "equalize", 2],
    ["A", "equalize", 4],
    ["A", "equalize", 6],
]


def run_setting(setting, image):
    """Apply one setting to one image and return the predicted 0/1 mask."""
    name, method, threshold = setting
    if name == "trivial baseline":
        return pipeline.trivial_baseline(image)
    if name == "simple baseline":
        return pipeline.simple_baseline(image)
    return pipeline.pipeline_a(image, method, threshold)


pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs, seed=SPLIT_SEED)   # the test set is NOT used here
print("Development images:", len(dev), "  settings:", len(SETTINGS))

iou_lists = []
recall_lists = []
seconds = []
for setting in SETTINGS:
    iou_lists.append([])
    recall_lists.append([])
    seconds.append(0.0)

for number, (image_path, mask_path) in enumerate(dev, start=1):
    image, truth = data.load_pair(image_path, mask_path)    # each image is loaded once
    for i, setting in enumerate(SETTINGS):
        start = time.time()
        predicted = run_setting(setting, image)
        seconds[i] = seconds[i] + (time.time() - start)
        iou_lists[i].append(metrics.iou(predicted, truth))
        recall_lists[i].append(metrics.recall(predicted, truth))
    if number % 50 == 0:
        print("  done", number, "images")

print()
print("run  pipeline          method               threshold   IoU    std    recall")
for i, setting in enumerate(SETTINGS):
    name, method, threshold = setting
    iou_mean = float(np.mean(iou_lists[i]))
    iou_std = float(np.std(iou_lists[i]))
    recall_mean = float(np.mean(recall_lists[i]))
    if name == "A":
        stage = "enhancement + threshold"
    else:
        stage = "segmentation"
    run_id = experiment_log.log_run(AUTHOR, name, stage, method, "threshold=" + str(threshold),
                                    SPLIT_SEED, seconds[i] / len(dev),
                                    iou_mean, iou_std, recall_mean)
    print(str(run_id).rjust(3), " ", name.ljust(17), method.ljust(20), str(threshold).ljust(9),
          round(iou_mean, 3), " ", round(iou_std, 3), " ", round(recall_mean, 3))

print()
print("Every row was added to experiments/log.csv")
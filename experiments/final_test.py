"""Final evaluation on the TEST set (137 images). Run it ONCE, after the settings are fixed.

Methods: the two baselines, Pipeline A (its best setting), and Pipelines B and C with the
settings in configs/pipeline_c.json, which were chosen on the development set only.
It prints the results table, saves it to experiments/test_results.csv, saves Pipeline C's
result for every test image to experiments/test_per_image.csv (used by the failure
analysis), and adds one row per method to experiments/log.csv.
Run from the project folder:  python experiments/final_test.py
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import evaluate
import experiment_log
import pipeline

AUTHOR = "Mohamed Waly"
SPLIT_SEED = 42
ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "configs" / "pipeline_c.json", encoding="utf-8") as f:
    CONFIG = json.load(f)


def run_trivial(image):
    return pipeline.trivial_baseline(image)


def run_simple(image):
    return pipeline.simple_baseline(image)


def run_a(image):
    return pipeline.pipeline_a(image, "stretch", 100)


def run_b(image):
    return pipeline.pipeline_b(image, CONFIG["enhance"], CONFIG["smooth"],
                               CONFIG["smooth_size"], CONFIG["d0"],
                               CONFIG["block_size"], CONFIG["c"])


def run_c(image):
    return pipeline.pipeline_c(image, CONFIG["enhance"], CONFIG["smooth"],
                               CONFIG["smooth_size"], CONFIG["d0"],
                               CONFIG["block_size"], CONFIG["c"],
                               CONFIG["se_shape"], CONFIG["se_size"], CONFIG["min_area"])


# Every method: [name, pipeline and settings (for the log), function]
METHODS = [
    ["trivial baseline", "baseline", "threshold=127", run_trivial],
    ["simple baseline", "baseline", "otsu + 3x3 opening", run_simple],
    ["Pipeline A", "A", "stretch threshold=100", run_a],
    ["Pipeline B", "B", "configs/pipeline_c.json without clean-up", run_b],
    ["Pipeline C", "C", "configs/pipeline_c.json", run_c],
]

pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs, seed=SPLIT_SEED)
print("TEST images:", len(test))
print()
print("method             IoU mean  IoU std  recall  area error %  s / image")

results = []
rows_c = []
for name, pipeline_name, params, method in METHODS:
    rows = evaluate.evaluate(test, method)
    summary = evaluate.summarize(rows)
    experiment_log.log_run(AUTHOR, pipeline_name, "test set", name, params,
                           SPLIT_SEED, summary["seconds_mean"], summary["iou_mean"],
                           summary["iou_std"], summary["recall_mean"])
    print(name.ljust(18), str(round(summary["iou_mean"], 3)).ljust(9),
          str(round(summary["iou_std"], 3)).ljust(8),
          str(round(summary["recall_mean"], 3)).ljust(7),
          str(round(summary["area_error_mean"], 3)).ljust(13),
          round(summary["seconds_mean"], 4))
    results.append([name, round(summary["iou_mean"], 3), round(summary["iou_std"], 3),
                    round(summary["recall_mean"], 3), round(summary["area_error_mean"], 3),
                    round(summary["seconds_mean"], 4)])
    if name == "Pipeline C":
        rows_c = rows

with open(ROOT / "experiments" / "test_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["method", "iou_mean", "iou_std", "recall_mean", "area_error_mean",
                     "seconds_per_image"])
    writer.writerows(results)

with open(ROOT / "experiments" / "test_per_image.csv", "w", newline="",
          encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["name", "iou", "recall", "area_error"])
    for row in rows_c:
        writer.writerow([row["name"], round(row["iou"], 4), round(row["recall"], 4),
                         round(row["area_error"], 4)])

print()
print("Saved: experiments/test_results.csv and experiments/test_per_image.csv")
print("Every method was added to experiments/log.csv")
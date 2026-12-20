"""Per-image table of the TEST set: metrics of the final pipeline and both baselines, and
the measurement and decision of the final pipeline (Pipeline C) for every image.

The settings are the fixed ones in configs/pipeline_c.json; nothing is tuned here.
For every test image it saves to experiments/test_measurements.csv:
  - IoU, recall and area error (%) of the trivial baseline, the simple baseline and C
  - for C: number of crack pieces, crack area (%), the box around the crack, the decision
  - the decision from the true mask, so we can see if the decision of C was right
Run from the project folder:  python experiments/test_measurements.py
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import metrics
import morphology
import pipeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "test_measurements.csv"
with open(ROOT / "configs" / "pipeline_c.json", encoding="utf-8") as f:
    CONFIG = json.load(f)


def run_c(image):
    return pipeline.pipeline_c(image, CONFIG["enhance"], CONFIG["smooth"],
                               CONFIG["smooth_size"], CONFIG["d0"],
                               CONFIG["block_size"], CONFIG["c"],
                               CONFIG["se_shape"], CONFIG["se_size"], CONFIG["min_area"])


METHODS = [["trivial", pipeline.trivial_baseline],
           ["simple", pipeline.simple_baseline],
           ["C", run_c]]

pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs, seed=42)

rows = []
for image_path, mask_path in test:
    image, truth = data.load_pair(image_path, mask_path)
    row = {"name": Path(image_path).name}
    for name, method in METHODS:
        predicted = method(image)
        row[name + "_iou"] = round(metrics.iou(predicted, truth), 3)
        row[name + "_recall"] = round(metrics.recall(predicted, truth), 3)
        row[name + "_area_error"] = round(metrics.area_error(predicted, truth), 3)
    found = morphology.measure(predicted)
    real = morphology.measure(truth)
    row["C_pieces"] = found["pieces"]
    row["C_area_percent"] = round(found["area_percent"], 3)
    row["C_box"] = " ".join(str(v) for v in found["box"]) if found["box"] else "none"
    row["C_decision"] = morphology.decide(found["area_percent"])
    row["true_area_percent"] = round(real["area_percent"], 3)
    row["true_decision"] = morphology.decide(real["area_percent"])
    rows.append(row)

with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

# How often was the decision of C right?
right = 0
missed = 0
false_alarm = 0
for row in rows:
    if row["C_decision"] == row["true_decision"]:
        right += 1
    elif row["true_decision"] == "needs inspection":
        missed += 1
    else:
        false_alarm += 1
needs = sum(1 for row in rows if row["true_decision"] == "needs inspection")
print("Test images:", len(rows))
print("Images that truly need inspection:", needs)
print("Decision right:", right, "of", len(rows))
print("Inspection missed (costly error):", missed)
print("Extra inspection (false alarm):", false_alarm)
print("Saved", OUT.relative_to(ROOT))

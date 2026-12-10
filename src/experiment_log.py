"""One experiment table for the whole project: experiments/log.csv.

Every run adds one row: run ID, date, author, pipeline, stage, method, parameters, seed,
processing time and the metric on the development set.
Owner: Mohamed Waly (Tech Lead)
"""

import csv
from datetime import datetime
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parents[1] / "experiments" / "log.csv"

COLUMNS = ["run_id", "date", "author", "pipeline", "stage", "method", "params", "seed",
           "seconds_per_image", "dev_iou_mean", "dev_iou_std", "dev_recall_mean"]


def next_run_id():
    """1 for the first run, then one more than the number of rows already in the log."""
    if not LOG_PATH.exists():
        return 1
    with open(LOG_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return len(rows) + 1


def log_run(author, pipeline, stage, method, params, seed, seconds_per_image,
            iou_mean, iou_std, recall_mean):
    """Add one row to experiments/log.csv and return its run ID."""
    is_new_file = not LOG_PATH.exists()
    run_id = next_run_id()

    row = {
        "run_id": run_id,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "author": author,
        "pipeline": pipeline,
        "stage": stage,
        "method": method,
        "params": params,
        "seed": seed,
        "seconds_per_image": round(seconds_per_image, 3),
        "dev_iou_mean": round(iou_mean, 3),
        "dev_iou_std": round(iou_std, 3),
        "dev_recall_mean": round(recall_mean, 3),
    }

    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if is_new_file:
            writer.writeheader()
        writer.writerow(row)
    return run_id
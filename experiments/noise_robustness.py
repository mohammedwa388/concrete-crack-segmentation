
"""Noise robustness of the final pipeline: 3 noise levels x 3 seeds (development set only).

Gaussian noise with sigma 10, 20 and 30 gray levels is added to every development image,
each time with 3 different seeds (0, 1, 2). The final Pipeline C (configs/pipeline_c.json)
runs on the noisy images twice: with its noise removal, and with the noise removal turned
off, to show what the noise removal is worth. Sigma 0 is the clean image.
One row per (sigma, noise removal) is printed and added to experiments/log.csv, and a
figure shows the mean IoU against sigma.
Run from the project folder: python experiments/noise_robustness.py
(Only Mohamed commits experiments/log.csv; do not add it to your commits.)
"""

import json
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
import restoration

AUTHOR = "Ahmed Ashraf"
SPLIT_SEED = 42
ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "experiments" / "figures"
with open(ROOT / "configs" / "pipeline_c.json", encoding="utf-8") as f:
    CONFIG = json.load(f)

SIGMAS = [0, 10, 20, 30]
SEEDS = [0, 1, 2]
REMOVAL = ["on", "off"]


def seeds_for(sigma):
    """The clean image (sigma 0) is the same for every seed, so it is run only once."""
    if sigma == 0:
        return [0]
    return SEEDS


def run_final(image, removal):
    """Final Pipeline C, with its noise removal "on" or "off"."""
    if removal == "on":
        smooth = CONFIG["smooth"]
    else:
        smooth = "none"
    return pipeline.pipeline_c(image, CONFIG["enhance"], smooth, CONFIG["smooth_size"],
                               CONFIG["d0"], CONFIG["block_size"], CONFIG["c"],
                               CONFIG["se_shape"], CONFIG["se_size"], CONFIG["min_area"])


pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs, seed=SPLIT_SEED)   # the test set is NOT used here
print("Development images:", len(dev))

# results[(sigma, removal, seed)] = list of IoU values, one per image
results = {}
recalls = {}
seconds = {}
for sigma in SIGMAS:
    for removal in REMOVAL:
        for seed in seeds_for(sigma):
            results[(sigma, removal, seed)] = []
            recalls[(sigma, removal, seed)] = []
            seconds[(sigma, removal, seed)] = 0.0

for number, (image_path, mask_path) in enumerate(dev, start=1):
    clean, truth = data.load_pair(image_path, mask_path)
    for sigma in SIGMAS:
        for seed in seeds_for(sigma):
            if sigma == 0:
                noisy = clean
            else:
                noisy = restoration.add_noise(clean, "gaussian", sigma, seed=seed)
            for removal in REMOVAL:
                start = time.time()
                mask = run_final(noisy, removal)
                seconds[(sigma, removal, seed)] += time.time() - start
                results[(sigma, removal, seed)].append(metrics.iou(mask, truth))
                recalls[(sigma, removal, seed)].append(metrics.recall(mask, truth))
    if number % 50 == 0:
        print("  done", number, "images")

print()
print("run  sigma  removal  IoU     seed spread  recall")
curves = {}
spreads = {}
for removal in REMOVAL:
    curves[removal] = []
    spreads[removal] = []
for sigma in SIGMAS:
    for removal in REMOVAL:
        all_ious = []
        all_recalls = []
        seed_means = []
        total_seconds = 0.0
        for seed in seeds_for(sigma):
            all_ious = all_ious + results[(sigma, removal, seed)]
            all_recalls = all_recalls + recalls[(sigma, removal, seed)]
            seed_means.append(np.mean(results[(sigma, removal, seed)]))
            total_seconds += seconds[(sigma, removal, seed)]
        iou_mean = float(np.mean(all_ious))
        spread = float(np.std(seed_means))           # how much the 3 seeds disagree
        params = "gaussian sigma=" + str(sigma) + " removal=" + removal
        run_id = experiment_log.log_run(AUTHOR, "C", "noise robustness", "final config",
                                        params, SPLIT_SEED,
                                        total_seconds / len(all_ious), iou_mean,
                                        float(np.std(all_ious)), float(np.mean(all_recalls)))
        print(str(run_id).rjust(3), " ", str(sigma).ljust(6), removal.ljust(8),
              str(round(iou_mean, 3)).ljust(7), str(round(spread, 4)).ljust(12),
              round(float(np.mean(all_recalls)), 3))
        curves[removal].append(iou_mean)
        spreads[removal].append(spread)
print()
print("Every row was added to experiments/log.csv")

# Figure: mean IoU against sigma (error bars = spread between the 3 seeds)
plt.figure(figsize=(7, 5))
plt.errorbar(SIGMAS, curves["on"], yerr=spreads["on"], marker="o", capsize=4,
             label="noise removal on (final Pipeline C)")
plt.errorbar(SIGMAS, curves["off"], yerr=spreads["off"], marker="s", capsize=4,
             label="noise removal off")
plt.xticks(SIGMAS)
plt.xlabel("Gaussian noise sigma (gray levels)")
plt.ylabel("mean IoU on the 321 development images")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(FIGURES / "noise_robustness.png", dpi=80, bbox_inches="tight")
print("Figure saved: experiments/figures/noise_robustness.png")

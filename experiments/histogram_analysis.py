
"""Histograms and lighting of a typical and a difficult development image.

Run from the project folder:  python experiments/histogram_analysis.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import enhancement

FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

# 001 looks normal; 610 has a very bright top and uneven light. Both are in the dev set.
CHOSEN = {"001": "typical", "610": "difficult"}

pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs)

plt.figure(figsize=(13, 9))
row = 0

for image_path, mask_path in dev:
    if image_path.stem not in CHOSEN:
        continue

    label = CHOSEN[image_path.stem]
    image, truth = data.load_pair(image_path, mask_path)

    all_counts = enhancement.histogram_np(image)
    crack_counts = enhancement.histogram_np(image[truth == 1])
    quarters = enhancement.quarter_means_np(image)

    print("Image", image_path.name, "(" + label + ")")
    print("  darkest", image.min(), " brightest", image.max())
    print("  average crack pixel", round(image[truth == 1].mean(), 1),
          " average wall pixel", round(image[truth == 0].mean(), 1))

    for name, value in quarters.items():
        print("  quarter", name, round(value, 1))

    spread = max(quarters.values()) - min(quarters.values())
    print("  brightest quarter minus darkest quarter:", round(spread, 1))
    print()

    plt.subplot(2, 2, row * 2 + 1)
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title(image_path.name + " (" + label + ")")
    plt.axis("off")

    plt.subplot(2, 2, row * 2 + 2)
    plt.plot(all_counts, label="all pixels")
    plt.plot(crack_counts * 20, label="crack pixels (x20)")
    plt.xlabel("gray value")
    plt.ylabel("number of pixels")
    plt.legend()
    plt.title("histogram of " + image_path.name)

    row = row + 1

plt.tight_layout()
plt.savefig(FIGURES / "histograms.png", dpi=80)
print("Figure saved in experiments/figures/histograms.png")

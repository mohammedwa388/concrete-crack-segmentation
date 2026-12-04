
"""Compare smoothing and sharpening filters on a development image (Lecture 4).

For each filter it prints how much darker the crack is than the wall (bigger = easier to
separate) and how grainy the wall is (std of the wall pixels; smaller = smoother).
Run from the project folder: python experiments/smoothing_sharpening.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import enhancement

FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs)
image_path, mask_path = dev[0]
image, truth = data.load_pair(image_path, mask_path)
print("Image:", image_path.name)

results = [
    ("original", image),
    ("mean 3x3", enhancement.mean_filter_np(image, 3)),
    ("mean 7x7", enhancement.mean_filter_np(image, 7)),
    ("gaussian 3x3", enhancement.gaussian_filter(image, 3)),
    ("median 3x3", enhancement.median_filter_np(image, 3)),
    ("median 7x7", enhancement.median_filter_np(image, 7)),
    ("laplacian sharpen", enhancement.laplacian_sharpen(image)),
    ("gradient sharpen", enhancement.gradient_sharpen(image)),
]

print()
print("filter               crack darker by   wall grain (std)")
for name, filtered in results:
    contrast = filtered[truth == 0].mean() - filtered[truth == 1].mean()
    grain = filtered[truth == 0].std()
    print(name.ljust(20), str(round(contrast, 1)).rjust(10), str(round(grain, 1)).rjust(16))

# a 120 x 120 piece around the crack, so the effect of each filter is visible
rows, cols = np.nonzero(truth)
r = rows[len(rows) // 2]
c = cols[len(cols) // 2]

plt.figure(figsize=(16, 8))
for i, (name, filtered) in enumerate(results):
    plt.subplot(2, 4, i + 1)
    plt.imshow(filtered[r - 60 : r + 60, c - 60 : c + 60], cmap="gray", vmin=0, vmax=255)
    plt.title(name)
    plt.axis("off")

plt.savefig(FIGURES / "smoothing_sharpening.png", dpi=80, bbox_inches="tight")
print()
print("Figure saved in experiments/figures/smoothing_sharpening.png")

"""Compare the edge detectors on development images.

Each detector's strongest 2 % of pixels become the predicted crack, and the IoU with the true
mask is averaged over the first 20 development images (cracks cover about 1-2 % of an image).
Run from the project folder:  python experiments/edge_comparison.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import metrics
import segmentation

FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

DETECTORS = [
    ("Roberts", segmentation.roberts_edges),
    ("Prewitt", segmentation.prewitt_edges),
    ("Sobel", segmentation.sobel_edges),
    ("Laplacian", segmentation.laplacian_edges),
    ("LoG sigma 2", segmentation.log_edges),
]

pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs)
images = dev[:20]

scores = {}
for name, detector in DETECTORS:
    scores[name] = []

for image_path, mask_path in images:
    image, truth = data.load_pair(image_path, mask_path)
    for name, detector in DETECTORS:
        predicted = segmentation.strongest_pixels(detector(image), percent=2.0)
        scores[name].append(metrics.iou(predicted, truth))

print("Mean IoU over", len(images), "development images (strongest 2 % of pixels):")
for name, detector in DETECTORS:
    print("  ", name.ljust(12), round(np.mean(scores[name]), 3))

# figure for the first development image
image, truth = data.load_pair(*dev[0])
plt.figure(figsize=(18, 4))
plt.subplot(1, 6, 1)
plt.imshow(truth, cmap="gray")
plt.title("true crack (" + dev[0][0].name + ")")
plt.axis("off")
for i, (name, detector) in enumerate(DETECTORS):
    plt.subplot(1, 6, i + 2)
    plt.imshow(segmentation.strongest_pixels(detector(image), percent=2.0), cmap="gray")
    plt.title(name)
    plt.axis("off")
plt.savefig(FIGURES / "edge_comparison.png", dpi=80, bbox_inches="tight")
print("Figure saved in experiments/figures/edge_comparison.png")
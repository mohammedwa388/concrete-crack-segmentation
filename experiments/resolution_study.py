"""Resolution and gray-level study on one development image (Lecture 2).

Shows what happens when the image gets fewer pixels (sampling) or fewer gray levels
(quantization). For each setting it prints how much darker the crack is than the wall:
while that difference stays clear, the task is still possible.
Run from the project folder:  python experiments/resolution_study.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import metrics
import pipeline


def crack_contrast(image, truth):
    """Average wall brightness minus average crack brightness."""
    crack_mean = image[truth == 1].mean()
    wall_mean = image[truth == 0].mean()
    return wall_mean - crack_mean

FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs)
image_path, mask_path = dev[0]
print("Image:", image_path.name)

# ---------- 1) fewer pixels (sampling) ----------
scales = [1, 0.5, 0.25, 0.125]
plt.figure(figsize=(16, 5))
for i, scale in enumerate(scales):
    image, truth = data.load_pair(image_path, mask_path, scale=scale)
    score = metrics.iou(pipeline.trivial_baseline(image), truth)
    contrast = crack_contrast(image, truth)
    print("scale", scale, "size", image.shape,
          " crack is darker by", round(contrast, 1), " trivial IoU", round(score, 3))

    plt.subplot(1, len(scales), i + 1)
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title("scale " + str(scale) + "  " + str(image.shape))
    plt.axis("off")
plt.savefig(FIGURES / "resolution_scales.png", dpi=80, bbox_inches="tight")
plt.close()


# ---------- 2) fewer gray levels (quantization) ----------
def reduce_gray_levels(image, levels):
    """Keep only `levels` gray values, e.g. 256 -> 16 levels means steps of 16."""
    step = 256 // levels
    return (image // step) * step


image, truth = data.load_pair(image_path, mask_path)   # default scale 0.25
levels_list = [256, 64, 16, 4]
plt.figure(figsize=(16, 5))
for i, levels in enumerate(levels_list):
    reduced = reduce_gray_levels(image, levels)
    contrast = crack_contrast(reduced, truth)
    print("gray levels", levels, " crack is darker by", round(contrast, 1))

    plt.subplot(1, len(levels_list), i + 1)
    plt.imshow(reduced, cmap="gray", vmin=0, vmax=255)
    plt.title(str(levels) + " gray levels")
    plt.axis("off")
plt.savefig(FIGURES / "resolution_gray_levels.png", dpi=80, bbox_inches="tight")
plt.close()

print("Figures saved in experiments/figures/")
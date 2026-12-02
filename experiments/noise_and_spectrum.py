"""Noise and frequency analysis on development images.

1) The four noise types on a piece of a real image, with PSNR against the clean piece.
2) The centred spectrum of three development images.
Run from the project folder:  python experiments/noise_and_spectrum.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import frequency
import metrics
import restoration

FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs)

# ---------- 1) noise on a 200 x 200 piece around the crack ----------
image, truth = data.load_pair(*dev[0])
rows, cols = np.nonzero(truth)
r = rows[len(rows) // 2]
c = cols[len(cols) // 2]
piece = image[r - 100 : r + 100, c - 100 : c + 100]

settings = [("gaussian", 20), ("salt_pepper", 0.05), ("speckle", 0.2), ("poisson", 0)]
plt.figure(figsize=(16, 4))
plt.subplot(1, 5, 1)
plt.imshow(piece, cmap="gray", vmin=0, vmax=255)
plt.title("clean")
plt.axis("off")
print("Noise on a 200 x 200 piece of", dev[0][0].name, "(seed 42):")
for i, (kind, level) in enumerate(settings):
    noisy = restoration.add_noise(piece, kind, level, seed=42)
    value = metrics.psnr(piece, noisy)
    print("  ", kind, "level", level, " PSNR", round(value, 2), "dB")

    plt.subplot(1, 5, i + 2)
    plt.imshow(noisy, cmap="gray", vmin=0, vmax=255)
    plt.title(kind + "  PSNR " + str(round(value, 1)))
    plt.axis("off")
plt.savefig(FIGURES / "noise_types.png", dpi=80, bbox_inches="tight")
plt.close()

# ---------- 2) spectrum of three development images ----------
plt.figure(figsize=(12, 8))
for i in range(3):
    image_path, mask_path = dev[i]
    image, truth = data.load_pair(image_path, mask_path)
    spec = frequency.spectrum(image)

    plt.subplot(2, 3, i + 1)
    plt.imshow(image, cmap="gray", vmin=0, vmax=255)
    plt.title(image_path.name)
    plt.axis("off")

    plt.subplot(2, 3, i + 4)
    plt.imshow(spec, cmap="gray")
    plt.title("spectrum of " + image_path.name)
    plt.axis("off")
plt.savefig(FIGURES / "spectra.png", dpi=80, bbox_inches="tight")
plt.close()
print("Figures saved in experiments/figures/")
"""Frequency-domain filtering on a development image (Lecture 5).

1) Gaussian noise (sigma 20) is removed with ideal, Butterworth and Gaussian low-pass filters
   at three cutoffs D0, and compared with the equivalent spatial filter (Gaussian blur).
2) The spectrum before and after filtering, and the ringing of the ideal filter.
Run from the project folder:  python experiments/frequency_filters.py
"""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data
import frequency
import metrics
import restoration

FIGURES = Path(__file__).resolve().parent / "figures"
FIGURES.mkdir(exist_ok=True)

pairs = data.list_pairs()
dev, test = data.split_dev_test(pairs)
image_path, mask_path = dev[0]
clean, truth = data.load_pair(image_path, mask_path)
noisy = restoration.add_noise(clean, "gaussian", 20, seed=42)
shape = clean.shape
print("Image:", image_path.name, " noise: gaussian sigma 20, seed 42")
print("PSNR of the noisy image:", round(metrics.psnr(clean, noisy), 2), "dB")

# ---------- 1) low-pass filters at three cutoffs ----------
print()
print("PSNR in dB (higher = closer to the clean image)")
print("filter        D0=30    D0=60    D0=90")
filters = [("ideal", frequency.ideal_lowpass),
           ("butterworth", frequency.butterworth_lowpass),
           ("gaussian", frequency.gaussian_lowpass)]
for name, make_filter in filters:
    line = name.ljust(12)
    for d0 in [30, 60, 90]:
        cleaned = frequency.apply_frequency_filter(noisy, make_filter(shape, d0))
        line = line + str(round(metrics.psnr(clean, cleaned), 2)).rjust(9)
    print(line)

spatial = cv2.GaussianBlur(noisy, (5, 5), 0, borderType=cv2.BORDER_REPLICATE)
print("spatial Gaussian blur 5x5:", round(metrics.psnr(clean, spatial), 2), "dB")

# ---------- 2) spectrum before / after, and ringing ----------
gaussian_60 = frequency.apply_frequency_filter(noisy, frequency.gaussian_lowpass(shape, 60))
ideal_30 = frequency.apply_frequency_filter(clean, frequency.ideal_lowpass(shape, 30))
butter_30 = frequency.apply_frequency_filter(clean, frequency.butterworth_lowpass(shape, 30))

pictures = [
    ("noisy", noisy),
    ("spectrum of noisy", frequency.spectrum(noisy)),
    ("gaussian low-pass D0=60", gaussian_60),
    ("spectrum after filtering", frequency.spectrum(gaussian_60)),
    ("ideal D0=30: ringing", ideal_30),
    ("butterworth D0=30: no ringing", butter_30),
]
plt.figure(figsize=(15, 9))
for i, (title, picture) in enumerate(pictures):
    plt.subplot(2, 3, i + 1)
    plt.imshow(picture, cmap="gray")
    plt.title(title)
    plt.axis("off")
plt.savefig(FIGURES / "frequency_filters.png", dpi=80, bbox_inches="tight")
print()
print("Figure saved in experiments/figures/frequency_filters.png")
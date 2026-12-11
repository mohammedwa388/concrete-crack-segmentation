# Noise removal inside Pipeline B (week 3)

Development set only (321 images, split seed 42). Pipeline B = contrast stretching,
noise removal, adaptive threshold (block 31, c 30). Script: `experiments/smoothing_ablation.py`.

| Run | Noise removal | D0 | Mean IoU | Std | Recall |
|-----|---------------|----|----------|-----|--------|
| 20 | median 3 x 3 | - | 0.513 | 0.095 | 0.601 |
| 21 | none | - | 0.448 | 0.106 | 0.618 |
| 22 | Gaussian 3 x 3 (spatial) | - | 0.525 | 0.094 | 0.624 |
| 23 | Gaussian low-pass (frequency) | 30 | 0.199 | 0.155 | 0.201 |
| 24 | Gaussian low-pass (frequency) | 60 | 0.518 | 0.120 | 0.542 |
| 25 | Gaussian low-pass (frequency) | 90 | 0.557 | 0.099 | 0.602 |

## What we found

1. Without noise removal (ablation) the mean IoU was 0.448, while the median 3 x 3 gave 0.513.
2. Median vs Gaussian (both 3 x 3): Gaussian was better (0.525 vs 0.513), and it also achieved higher recall (0.624 vs 0.601).
3. Frequency domain: D0 = 30 gave 0.199, D0 = 60 gave 0.518, and D0 = 90 gave 0.557.
   A small D0 removes too many high frequencies, so the thin crack itself is weakened or lost.
   Increasing D0 preserves more crack structure and improves IoU.
4. The best setting in this study was Gaussian low-pass in the frequency domain with D0 = 90.

![Masks of every setting](figures/smoothing_ablation.png)

## Chosen setting

Noise removal = Gaussian low-pass in the frequency domain with D0 = 90.

This setting achieved the highest mean IoU (0.557).
# Threshold methods (week 3)

Development set only (321 images, split seed 42). Every image was first contrast-stretched
and median-filtered (3 x 3), then thresholded. Script: `experiments/threshold_study.py`.

| Run | Method | Block | c | Mean IoU | Std | Recall |
|-----|--------|-------|---|----------|-----|--------|
|     | global (100) | - | - |  |  |  |
|     | Otsu | - | - |  |  |  |
|     | adaptive | 31 | 30 |  |  |  |
|     | adaptive | 15 | 30 |  |  |  |
|     | adaptive | 61 | 30 |  |  |  |
|     | adaptive | 31 | 20 |  |  |  |
|     | adaptive | 31 | 40 |  |  |  |

## What we found

1. Global vs adaptive (ablation): the global threshold gave ___ and the adaptive threshold
   gave ___. The adaptive threshold compares every pixel with its own neighbourhood, so a
   shadow or uneven light on the wall does not move the whole threshold.
2. Otsu gave ___. Otsu looks for two big groups of gray levels, but the crack is only a few
   percent of the pixels, so the split falls inside the wall texture.
3. Block size: 15 gave ___, 31 gave ___, 61 gave ___.
4. c: 20 gave ___, 30 gave ___, 40 gave ___. A small c also marks wall texture as crack;
   a big c misses the light parts of the crack.

![Masks of every setting](figures/threshold_study.png)

## Chosen setting

Adaptive threshold with block = ___ and c = ___ (the highest mean IoU on the development set).
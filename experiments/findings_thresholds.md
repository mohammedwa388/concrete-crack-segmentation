# Threshold methods (week 3)

Development set only (321 images, split seed 42). Every image was first contrast-stretched
and median-filtered (3 x 3), then thresholded. Script: `experiments/threshold_study.py`.

| Run | Method       | Block | c   | Mean IoU | Std   | Recall |
| --- | ------------ | ----- | --- | -------- | ----- | ------ |
| 20  | global (100) | -     | -   | 0.455    | 0.153 | 0.515  |
| 21  | Otsu         | -     | -   | 0.078    | 0.174 | 0.909  |
| 22  | adaptive     | 31    | 30  | 0.513    | 0.095 | 0.601  |
| 23  | adaptive     | 15    | 30  | 0.446    | 0.079 | 0.497  |
| 24  | adaptive     | 61    | 30  | 0.537    | 0.111 | 0.658  |
| 25  | adaptive     | 31    | 20  | 0.438    | 0.124 | 0.666  |
| 26  | adaptive     | 31    | 40  | 0.502    | 0.087 | 0.538  |

## What we found

1. Global vs adaptive (ablation): the global threshold gave 0.455 and the adaptive threshold
   gave 0.513. The adaptive threshold compares every pixel with its own neighbourhood, so a
   shadow or uneven light on the wall does not move the whole threshold.
2. Otsu gave 0.078. Otsu looks for two big groups of gray levels, but the crack is only a few
   percent of the pixels, so the split falls inside the wall texture.
3. Block size: 15 gave 0.446, 31 gave 0.513, 61 gave 0.537.
4. c: 20 gave 0.438, 30 gave 0.513, 40 gave 0.502. A small c also marks wall texture as crack;
   a big c misses the light parts of the crack.

![Masks of every setting](figures/threshold_study.png)

## Chosen setting

Adaptive threshold with block = 61 and c = 30 (the highest mean IoU on the development set).
Block 61 is at the edge of the range we tried, so the final tuning (week 4) tries 91 and 121.

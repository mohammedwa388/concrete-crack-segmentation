
# Enhancement inside Pipeline B (week 3)

Development set only (321 images, split seed 42). Pipeline B = enhancement, median filter,
adaptive threshold (block 31, c 30). Script: `experiments/enhancement_study.py`.

| Run | Enhancement | Median size | Mean IoU | Std | Recall |
|-----|-------------|-------------|----------|-----|--------|
| 20 | contrast stretching | 3 | 0.513 | 0.095 | 0.601 |
| 21 | none | 3 | 0.506 | 0.095 | 0.566 |
| 22 | histogram equalization | 3 | 0.115 | 0.087 | 0.651 |
| 23 | contrast stretching | 5 | 0.515 | 0.109 | 0.557 |
| 24 | contrast stretching | 7 | 0.457 | 0.146 | 0.478 |

## What we found

1. Without enhancement (ablation) the mean IoU was 0.506, with contrast stretching 0.513.
2. Histogram equalization gave 0.115. It spreads the gray levels of the wall texture too, so
   many small dark spots of the wall may become as dark as the crack.
3. Median size: 3 gave 0.513, 5 gave 0.515, 7 gave 0.457. The crack is only a few pixels wide,
   so a big window may replace crack pixels with wall pixels and break up the crack.

![Masks of every setting](figures/enhancement_study.png)

## Chosen setting

Enhancement = contrast stretching with a 5 x 5 median filter.

This setting achieved the highest mean IoU (0.515), although
the 3 x 3 median filter achieved higher recall (0.601).

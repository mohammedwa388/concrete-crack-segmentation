# Failure analysis: the 20 worst test images of Pipeline C (week 4)

Test set (137 images), final settings (`configs/pipeline_c.json`), run once.
Script: `experiments/failure_analysis.py`. Colours in the figure: green = crack found,
red = crack missed, blue = false alarm (wall marked as crack).

![The 20 worst test images](figures/worst_20.png)

| Rank | Image | IoU | Recall | True area % | Found area % | Main problem |
|------|-------|-----|--------|-------------|--------------|--------------|
| 1 | 032.jpg | 0.104 | 0.139 | 0.39 | 0.19 | faint crack missed |
| 2 | 031.jpg | 0.186 | 0.200 | 0.44 | 0.12 | faint crack missed |
| 3 | 236.jpg | 0.188 | 0.192 | 8.68 | 1.84 | wide crack, inside missed |
| 4 | 030.jpg | 0.223 | 0.228 | 0.40 | 0.10 | faint crack missed |
| 5 | 549.JPG | 0.286 | 0.295 | 4.96 | 1.61 | wide crack, inside missed |
| 6 | 038.jpg | 0.378 | 0.584 | 0.69 | 0.78 | thin branches missed + specks |
| 7 | 029.jpg | 0.399 | 0.455 | 0.59 | 0.35 | faint crack missed (stained wall) |
| 8 | 039.jpg | 0.400 | 0.611 | 0.70 | 0.80 | thin branches missed |
| 9 | 084.jpg | 0.424 | 0.812 | 0.83 | 1.43 | false alarms (dark spots) |
| 10 | 040.jpg | 0.426 | 0.446 | 1.11 | 0.55 | thin branches missed |
| 11 | 091.jpg | 0.431 | 0.684 | 0.72 | 0.92 | false alarms (dark spots) |
| 12 | 026.jpg | 0.435 | 0.531 | 0.57 | 0.43 | faint crack missed |
| 13 | 373.JPG | 0.456 | 0.535 | 2.67 | 1.89 | wide crack, inside missed |
| 14 | 138.jpg | 0.464 | 0.546 | 2.63 | 1.90 | wide crack, inside missed |
| 15 | 566.JPG | 0.471 | 0.815 | 1.88 | 2.91 | false alarms (stain) |
| 16 | 581.JPG | 0.481 | 0.526 | 1.09 | 0.68 | thin branches missed |
| 17 | 417.JPG | 0.489 | 0.930 | 1.19 | 2.17 | false alarms (holes in the wall) |
| 18 | 255.jpg | 0.490 | 0.709 | 0.84 | 0.98 | false alarms (dark border) |
| 19 | 093.jpg | 0.498 | 0.547 | 1.05 | 0.67 | thin branches missed |
| 20 | 134.jpg | 0.498 | 0.641 | 1.27 | 1.18 | thin branches missed |

## Kinds of failure

| Kind of failure | What it looks like in the figure | Images | Count |
|-----------------|----------------------------------|--------|-------|
| Thin or faint crack missed | thin red lines next to the green crack, or a whole faint crack in red | 1, 2, 4, 6, 7, 8, 10, 12, 16, 19, 20 | 11 |
| Inside of a wide crack missed | red patches in the middle of a wide crack | 3, 5, 13, 14 | 4 |
| False alarms on the wall | blue spots: dark stains, holes, the dark image border | 9, 11, 15, 17, 18 | 5 |

## What this means

1. The most common failure is a thin or faint crack that is missed (11 of the 20 images).
   The stage that causes it is the adaptive threshold: a faint branch is less than c = 30
   gray levels darker than its neighbourhood, so it is never marked. The few short pieces
   that are marked are then removed as "small groups" (min_area 60).
2. In 13 of the 20 images the found area is smaller than the true area, so the pipeline
   misses crack more often than it invents it.
3. Wide cracks (4 images) fail in the threshold stage too: inside a wide crack the
   91 x 91 neighbourhood is mostly crack, so its mean is dark and the middle of the crack is
   not darker than it by c. Hole filling cannot help, because the missed part touches the
   background and is not a closed hole.
4. False alarms (5 images) are dark spots, holes and stains that are darker than the wall
   around them, exactly like a crack. Removing small groups deletes the small ones only.

## Proposed fix (not tested)

Hysteresis thresholding for the most common failure: keep the strict threshold (c = 30)
to find the sure crack, then also accept pixels that pass a looser threshold (for example
c = 15) only if they touch the sure crack. Faint branches that grow out of the main crack
would be kept, while isolated texture and spots that only pass the loose threshold would
still be rejected.

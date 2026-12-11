# Morphology clean-up: Pipeline B vs Pipeline C (week 3)

Development set only (321 images, split seed 42). Pipeline C = Pipeline B, then closing,
hole filling and removal of small groups. Script: `experiments/morphology_study.py`.

| Run | Setting | Mean IoU | Std | Recall |
|-----|---------|----------|-----|--------|
| 9  | no clean-up (Pipeline B) | 0.513 | 0.095 | 0.601 |
| 10 | square 5 | 0.571 | 0.100 | 0.618 |
| 11 | cross 5 | 0.562 | 0.101 | 0.601 |
| 12 | disk 5 | 0.568 | 0.101 | 0.610 |
| 13 | square 3 | 0.561 | 0.099 | 0.599 |
| 14 | square 7 | 0.579 | 0.101 | 0.637 |
| 15 | min_area 10 | 0.551 | 0.100 | 0.625 |
| 16 | min_area 60 | 0.579 | 0.104 | 0.610 |
| 17 | no closing | 0.554 | 0.099 | 0.587 |
| 18 | no hole filling | 0.566 | 0.098 | 0.613 |
| 19 | no removal | 0.530 | 0.101 | 0.628 |

## What we found

1. Pipeline B gave 0.513 and Pipeline C (square 5) gave 0.571 (ablation: morphology on/off),
   so the clean-up adds 0.058 mean IoU. Recall goes up too (0.601 to 0.618): closing joins
   broken pieces of the crack, and removing small groups deletes specks of wall texture.
2. Shape at size 5: square 0.571, cross 0.562, disk 0.568. The cross reaches less far along
   the diagonals, so it joins fewer diagonal gaps.
3. Size: 3 gave 0.561, 5 gave 0.571, 7 gave 0.579. A bigger element joins longer gaps; in the
   sizes we tried this helped more than it hurt by joining nearby wall spots to the crack.
4. min_area: 10 gave 0.551, 30 gave 0.571, 60 gave 0.579. Most false detections are small
   specks, so a bigger limit removes more of them; at 60 it did not yet delete enough real
   crack to lower the mean IoU.
5. Removing one step at a time: without closing 0.554, without hole filling 0.566,
   without removal 0.530. Removing small groups matters most (-0.041 when skipped), then
   closing (-0.017), and hole filling least (-0.005), because a thin crack has few holes.

![Every clean-up step on one image](figures/morphology_steps.png)

On this image the clean-up removes the specks at the bottom, but it also deletes the short
pieces of the lower branch, so its IoU drops slightly (0.459 to 0.449). This is a case for
the failure analysis.

## Chosen setting

Element = square, size 7, min_area = 60 (the best value of each factor). Both values are at
the edge of the range we tried and were tested one at a time, so in week 4 we check them
together, and one step further (size 9, min_area 100), before fixing Pipeline C's defaults.

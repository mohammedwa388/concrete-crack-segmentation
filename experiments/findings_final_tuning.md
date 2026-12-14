# Final tuning: the best setting of every stage together (week 4)

Development set only (321 images, split seed 42). Script: `experiments/final_tuning.py`.
The enhancement is contrast stretching in every row.

| Setting | Noise removal | Block | c | Clean-up | Mean IoU | Std | Recall |
|---------|---------------|-------|---|----------|----------|-----|--------|
| B as before | median 3 x 3 | 31 | 30 | - | 0.513 | 0.095 | 0.601 |
| B + D0 90 | frequency, D0 90 | 31 | 30 | - | 0.557 | 0.099 | 0.602 |
| block 61 | frequency, D0 90 | 61 | 30 | - | 0.606 | 0.111 | 0.695 |
| block 91 | frequency, D0 90 | 91 | 30 | - | 0.612 | 0.116 | 0.730 |
| block 121 | frequency, D0 90 | 121 | 30 | - | 0.609 | 0.120 | 0.748 |
| D0 120 | frequency, D0 120 | 91 | 30 | - | 0.599 | 0.115 | 0.728 |
| c 25 | frequency, D0 90 | 91 | 25 | - | 0.578 | 0.125 | 0.775 |
| c 35 | frequency, D0 90 | 91 | 35 | - | 0.612 | 0.116 | 0.681 |
| C square 7, 60 | frequency, D0 90 | 91 | 30 | square 7, min_area 60 | 0.636 | 0.125 | 0.740 |
| C square 9, 60 | frequency, D0 90 | 91 | 30 | square 9, min_area 60 | 0.634 | 0.124 | 0.749 |
| C square 7, 100 | frequency, D0 90 | 91 | 30 | square 7, min_area 100 | 0.638 | 0.129 | 0.733 |

![Mean IoU of every row](figures/final_tuning.png)

## What we found

1. Putting the winners together helps more than any single change: the frequency filter
   (D0 90) took Pipeline B from 0.513 to 0.557, and a bigger adaptive block took it to 0.612.
2. The values at the edge of the earlier studies were checked one step further. Block 91 is
   the peak (61: 0.606, 91: 0.612, 121: 0.609), and D0 120 is worse than D0 90 (0.599).
3. c 30 and c 35 give the same mean IoU (0.612), and c 25 is clearly worse (0.578).
4. The clean-up adds about 0.024 on top of the best Pipeline B (0.612 to 0.636).

Rule for ties: when two settings are within 0.005 mean IoU, we keep the one with the higher
recall, because a missed crack is the costly error. So we keep c 30 (recall 0.730, not 0.681)
and min_area 60 (recall 0.740, not 0.733 for min_area 100, which is only 0.002 higher).

## Final setting (configs/pipeline_c.json)

Contrast stretching, Gaussian low-pass in the frequency domain with D0 = 90, adaptive
threshold with block 91 and c 30, then closing with a 7 x 7 square, hole filling and removal
of groups smaller than 60 pixels. Mean IoU 0.636 and recall 0.740 on the development set
(the trivial baseline gave 0.449).
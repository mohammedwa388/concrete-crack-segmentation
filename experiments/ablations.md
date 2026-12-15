
# Four ablation studies

Each ablation removes (or replaces) one stage of Pipeline B / C and keeps everything else
the same. Development set only (321 images, split seed 42). Pipeline B here is contrast
stretching, median 3 x 3, adaptive threshold (block 31, c 30); Pipeline C adds the clean-up
(closing with a 5 x 5 square, hole filling, removal of groups smaller than 30 pixels).

| Stage removed | Without it | With it | Change in mean IoU | Recall without / with | Details |
|---------------|------------|---------|--------------------|-----------------------|---------|
| Enhancement (contrast stretching) | 0.506 | 0.513 | +0.007 | 0.566 / 0.601 | [findings_enhancement.md](findings_enhancement.md) |
| Noise removal (median 3 x 3) | 0.448 | 0.513 | +0.065 | 0.618 / 0.601 | [findings_smoothing.md](findings_smoothing.md) |
| Adaptive threshold (global 100 instead) | 0.455 | 0.513 | +0.058 | 0.515 / 0.601 | [findings_thresholds.md](findings_thresholds.md) |
| Morphological clean-up (Pipeline B instead of C) | 0.513 | 0.571 | +0.058 | 0.601 / 0.618 | [findings_morphology.md](findings_morphology.md) |

## What the ablations show

1. Noise removal matters most (+0.065). Without it the adaptive threshold also marks the
   grain of the wall, so many small false detections appear. Recall is a little higher
   without it (0.618), because nothing is blurred, but the false alarms cost much more.
2. The adaptive threshold and the clean-up are worth about the same (+0.058 each). The
   adaptive threshold handles uneven light; the clean-up joins broken pieces of the crack and
   removes specks.
3. Contrast stretching adds the least (+0.007), but it also raises recall (0.566 to 0.601),
   so it helps to find the faint parts of the crack.
4. Every stage helps, so the final pipeline keeps all four.

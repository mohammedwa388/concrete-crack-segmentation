# Findings: histograms and lighting (Week 1)

Images: `001` (typical) and `610` (difficult), both from the development set, loaded at scale 0.25.

Figure: `experiments/figures/histograms.png`.
Script: `experiments/histogram_analysis.py`.

| Finding | Evidence | Design decision |
|---|---|---|
| Crack and wall pixels overlap in the histogram | In 001 the average crack pixel is 112 and the average wall pixel 141, but many crack pixels lie inside the wall peak (about 120 to 150) | One global threshold may not separate them: compare global, Otsu and adaptive thresholds |
| Lighting is uneven in some photos | In 610 the brightest quarter is 57 gray levels brighter than the darkest one (001: only 11) | Use adaptive thresholding or background correction |
| The typical image uses only part of the gray range | 001 goes from 58 to 201, and most pixels sit between about 120 and 170 | Try contrast stretching and histogram equalization before thresholding |
| The difficult image is saturated at the top | 610 reaches 255 in its bright top part | Expect failures in over-exposed regions and report them in the failure analysis |
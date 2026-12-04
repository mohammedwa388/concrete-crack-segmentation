
# Findings: smoothing and sharpening (Week 2)

Image: `001` from the development set, scale 0.25.
Script: `experiments/smoothing_sharpening.py`.
Figure: `experiments/figures/smoothing_sharpening.png`.

"Crack darker by" = average wall pixel minus average crack pixel (bigger = easier to separate).

| Filter | Crack darker by | Wall grain (std) | What it means |
|---|---|---|---|
| Original | 29.2 | 9.7 | Reference |
| Mean 3x3 | 25.3 | 9.4 | Slight blur, the crack loses some contrast |
| Mean 7x7 | 15.9 | 9.2 | Too strong: the thin crack is smeared into the wall |
| Gaussian 3x3 | 26.2 | 9.5 | Keeps more contrast than the 3x3 mean |
| Median 3x3 | 26.4 | 9.4 | Keeps the crack best among the smoothing filters |
| Median 7x7 | 11.5 | 9.2 | Too strong: a crack thinner than half the window may disappear |
| Laplacian sharpen | 41.0 | 13.6 | Crack much darker, but the wall texture gets grainier too |
| Gradient sharpen | -25.2 | 13.4 | Brightens the edges, so the crack turns lighter than the wall |

**Design decisions**

- Smoothing before thresholding: use a 3x3 median or Gaussian; 7x7 kernels can destroy thin cracks.
- Sharpening: the Laplacian helps improve dark crack contrast; smoothing should be tested to control the extra grain.
- Gradient sharpening is not used for dark thin cracks in this experiment.

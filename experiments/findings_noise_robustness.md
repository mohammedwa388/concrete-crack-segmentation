# Noise robustness of the final pipeline (week 4)

Development set only (321 images, split seed 42). Gaussian noise with sigma 10, 20 and 30
gray levels was added to every development image with 3 different random seeds (0, 1, 2).
The final Pipeline C was run twice: with its noise removal turned on, and with the noise
removal turned off. Sigma 0 is the clean image.
Script: `experiments/noise_robustness.py`.

| Run | Sigma | Noise removal | Mean IoU | Seed spread | Recall |
|-----|-------|---------------|----------|-------------|--------|
| 20 | 0 | on  | 0.636 | 0.0000 | 0.740 |
| 21 | 0 | off | 0.544 | 0.0000 | 0.775 |
| 22 | 10 | on  | 0.631 | 0.0001 | 0.707 |
| 23 | 10 | off | 0.302 | 0.0006 | 0.821 |
| 24 | 20 | on  | 0.613 | 0.0003 | 0.683 |
| 25 | 20 | off | 0.014 | 0.0000 | 0.994 |
| 26 | 30 | on  | 0.602 | 0.0005 | 0.679 |
| 27 | 30 | off | 0.014 | 0.0000 | 1.000 |

## What we found

1. On the clean images (sigma 0), the final Pipeline C achieved 0.636 mean IoU with noise
   removal on, compared with 0.544 when the noise removal was turned off.
2. With noise removal on, the pipeline stayed strong as the noise increased:
   0.631 at sigma 10, 0.613 at sigma 20, and 0.602 at sigma 30.
3. With noise removal off, the mean IoU dropped sharply:
   0.302 at sigma 10, and only 0.014 at sigma 20 and sigma 30.
4. The seed spread stayed very small in every noisy setting, which means the results are stable
   and not due to lucky noise samples.
5. Recall without noise removal is very high at sigma 20 and 30 (0.994 and 1.000), but the IoU
   is almost zero. This means the pipeline marks almost everything as crack under strong noise,
   so it finds most crack pixels but also produces huge numbers of false positives.
6. Therefore, the noise-removal stage is essential for robustness.

![Mean IoU against Gaussian noise sigma](figures/noise_robustness.png)

## Conclusion

The final Pipeline C is robust to Gaussian noise when its noise-removal stage is kept on.
Even at sigma 30, the mean IoU remained 0.602. Without noise removal, the pipeline fails badly
under moderate and strong noise.
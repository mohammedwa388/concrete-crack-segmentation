"""Noise models and restoration filters.

Owner: Mohamed Hosny (Restoration & Frequency Engineer)
"""

import numpy as np


def add_noise(image, kind, level, seed=0):
    """Return a noisy copy of a uint8 image. The same seed always gives the same noise.

    kind and level:
      "gaussian"     level = standard deviation in gray values (e.g. 10, 20, 30)
      "salt_pepper"  level = share of pixels that become black or white (e.g. 0.02, 0.05)
      "speckle"      level = standard deviation of the multiplied noise (e.g. 0.1, 0.2)
      "poisson"      level is not used: Poisson noise depends on the pixel values themselves
    """
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float64)

    if kind == "gaussian":
        noise = rng.normal(0, level, image.shape)
        noisy = noisy + noise

    elif kind == "salt_pepper":
        chance = rng.random(image.shape)
        noisy[chance < level / 2] = 0                            # pepper (black)
        noisy[(chance >= level / 2) & (chance < level)] = 255    # salt (white)

    elif kind == "speckle":
        noise = rng.normal(0, level, image.shape)
        noisy = noisy + noisy * noise

    elif kind == "poisson":
        noisy = rng.poisson(noisy).astype(np.float64)

    else:
        raise ValueError("Unknown noise kind: " + kind)

    noisy = np.clip(noisy, 0, 255)
    return noisy.astype(np.uint8)
"""DFT, spectrum and frequency-domain filters (Lecture 5).

Owner: Mohamed Hosny (Restoration & Frequency Engineer)
"""

import numpy as np


def spectrum(image):
    """Centred log-magnitude spectrum of a grayscale image.

    1) fft2 moves the image to the frequency domain.
    2) fftshift moves the zero frequency (the DC component) to the centre.
    3) log(1 + |F|) shrinks the huge DC value so the rest becomes visible.
    """
    f = np.fft.fft2(image.astype(np.float64))
    f = np.fft.fftshift(f)
    magnitude = np.abs(f)
    return np.log(1 + magnitude)
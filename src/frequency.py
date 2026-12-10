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


def distance_from_centre(shape):
    """D(u, v) from Lecture 5: distance of every frequency from the centre of the spectrum."""
    rows, cols = shape
    u = np.arange(rows) - rows // 2
    v = np.arange(cols) - cols // 2
    v_grid, u_grid = np.meshgrid(v, u)
    return np.sqrt(u_grid * u_grid + v_grid * v_grid)


def ideal_lowpass(shape, d0):
    """Ideal low-pass filter: keep frequencies closer than d0 to the centre, drop the rest."""
    d = distance_from_centre(shape)
    return (d <= d0).astype(np.float64)


def butterworth_lowpass(shape, d0, order=2):
    """Butterworth low-pass filter:  H = 1 / (1 + (D / d0) ^ (2 * order)).  H = 0.5 at d0."""
    d = distance_from_centre(shape)
    return 1 / (1 + (d / d0) ** (2 * order))


def gaussian_lowpass(shape, d0):
    """Gaussian low-pass filter:  H = exp(-D^2 / (2 * d0^2)).  No ringing."""
    d = distance_from_centre(shape)
    return np.exp(-(d * d) / (2 * d0 * d0))


def highpass(lowpass_filter):
    """Any high-pass filter is 1 minus the matching low-pass filter."""
    return 1 - lowpass_filter

def apply_frequency_filter(image, filter_mask):
    """Filter an image in the frequency domain (Lecture 5).

    1) DFT and shift, so the zero frequency sits in the centre (like the spectrum).
    2) Multiply by the filter:  G(u, v) = H(u, v) * F(u, v).
    3) Shift back and inverse DFT; keep the real part and return a uint8 image.
    A high-pass result has negative values, which become 0 here (black).
    """
    f = np.fft.fftshift(np.fft.fft2(image.astype(np.float64)))
    g = f * filter_mask
    result = np.real(np.fft.ifft2(np.fft.ifftshift(g)))
    return np.clip(np.round(result), 0, 255).astype(np.uint8)
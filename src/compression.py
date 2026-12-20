"""Lossless compression of the final crack mask with run-length encoding (RLE).

The mask (0/1) is read row by row as one long line of pixels. RLE stores the first pixel
value and then the length of every run of equal pixels. Cracks are thin, so a mask is
mostly long runs of background, and the runs take far less space than the pixels.
Owner: Mohamed Waly
"""

import numpy as np


def rle_encode(mask):
    """Encode a 0/1 mask. Returns (first value, run lengths as a NumPy array, shape)."""
    flat = mask.reshape(-1)
    change = np.nonzero(flat[1:] != flat[:-1])[0] + 1     # where a new run starts
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [flat.size]))
    return int(flat[0]), (ends - starts).astype(np.uint32), mask.shape


def rle_decode(first, runs, shape):
    """Rebuild the mask from the first value and the run lengths."""
    values = (np.arange(len(runs)) + first) % 2          # the runs alternate 0, 1, 0, ...
    flat = np.repeat(values.astype(np.uint8), runs)
    return flat.reshape(shape)


def encoded_bytes(runs):
    """Size of the encoded mask in bytes: each run is stored in 2 bytes, or 4 if needed."""
    if len(runs) and runs.max() > 65535:
        return 4 * len(runs) + 1
    return 2 * len(runs) + 1


def compression_ratio(mask):
    """Original size / compressed size. The original stores each pixel in 1 byte."""
    first, runs, shape = rle_encode(mask)
    return mask.size / encoded_bytes(runs)

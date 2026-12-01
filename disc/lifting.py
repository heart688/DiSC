"""CDF 5/3 lifting on independent blocks, with nearest-endpoint extension."""

import numpy as np


def transform(series, bounds):
    lows, highs = [], []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        block = series[start:stop]
        even, odd = block[::2], block[1::2]
        if not len(odd):
            lows.append(even.copy())
            highs.append(odd.copy())
            continue
        next_even = even[np.minimum(np.arange(len(odd)) + 1, len(even) - 1)]
        detail = odd - (even[:len(odd)] + next_even) / 2
        index = np.arange(len(even))
        previous = detail[np.maximum(index - 1, 0)]
        following = detail[np.minimum(index, len(detail) - 1)]
        smooth = even + (previous + following) / 4
        lows.append(smooth * np.sqrt(2.0))
        highs.append(detail / np.sqrt(2.0))
    return np.concatenate(lows), np.concatenate(highs)


def inverse(low, high, bounds):
    blocks = []
    low_offset = high_offset = 0
    for start, stop in zip(bounds[:-1], bounds[1:]):
        length = stop - start
        low_count, high_count = (length + 1) // 2, length // 2
        smooth = low[low_offset:low_offset + low_count]
        detail = high[high_offset:high_offset + high_count]
        low_offset += low_count
        high_offset += high_count
        if not high_count:
            blocks.append(smooth.copy())
            continue
        detail = detail * np.sqrt(2.0)
        index = np.arange(low_count)
        even = smooth / np.sqrt(2.0) - (
            detail[np.maximum(index - 1, 0)] + detail[np.minimum(index, high_count - 1)]
        ) / 4
        next_even = even[np.minimum(np.arange(high_count) + 1, low_count - 1)]
        odd = detail + (even[:high_count] + next_even) / 2
        block = np.empty((length, low.shape[1]), dtype=np.float64)
        block[::2], block[1::2] = even, odd
        blocks.append(block)
    assert (low_offset, high_offset) == (len(low), len(high))
    return np.concatenate(blocks)

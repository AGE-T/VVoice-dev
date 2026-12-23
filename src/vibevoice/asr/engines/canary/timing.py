"""Word times from the decoder's attention to the audio.

While Canary writes a word it "looks at" the part of the sound where the word
is spoken. The best monotonic path through that attention gives the times.
"""
from __future__ import annotations

import numba
import numpy as np


@numba.njit(cache=True)
def _steps(cost):
    rows, cols = cost.shape
    total = np.full((rows + 1, cols + 1), np.inf)
    total[0, 0] = 0.0
    step = np.zeros((rows + 1, cols + 1), np.int8)
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            both, row, col = total[i - 1, j - 1], total[i - 1, j], total[i, j - 1]
            if both <= row and both <= col:
                best, step[i, j] = both, 0
            elif row <= col:
                best, step[i, j] = row, 1
            else:
                best, step[i, j] = col, 2
            total[i, j] = cost[i - 1, j - 1] + best
    return step


def token_frames(attention: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and last audio frame of each token; `attention` is tokens x frames."""
    # Frames that every token looks at (noise, silence) say nothing.
    centred = attention - attention.mean(axis=0)
    cost = -centred / (attention.std(axis=0) + 1e-6)
    step = _steps(np.ascontiguousarray(cost, dtype=np.float64))
    rows, cols = cost.shape
    first, last = np.zeros(rows, int), np.zeros(rows, int)
    i, j = rows, cols
    last[rows - 1] = cols - 1
    while i > 0 and j > 0:
        first[i - 1] = j - 1
        move = step[i, j]
        if move != 1:
            j -= 1
        if move != 2:
            i -= 1
            if i > 0:
                last[i - 1] = max(j - 1, 0)
    return first, last

"""Word times from the decoder's attention to the audio.

While Canary writes a word it "looks at" the part of the sound where the word
is spoken. The best monotonic path through that attention gives the times.
"""
from __future__ import annotations

import numpy as np


def _steps(cost):
    """Where the cheapest path into each cell comes from: 0 both, 1 row, 2 column.

    Cells on one diagonal do not depend on each other, so each is one step.
    """
    rows, cols = cost.shape
    total = np.full((rows + 1, cols + 1), np.inf)
    total[0, 0] = 0.0
    step = np.zeros((rows + 1, cols + 1), np.int8)
    for d in range(2, rows + cols + 1):
        i = np.arange(max(1, d - cols), min(rows, d - 1) + 1)
        j = d - i
        options = np.stack([total[i - 1, j - 1], total[i - 1, j], total[i, j - 1]])
        best = options.argmin(0)                       # the first one of equals
        step[i, j] = best
        total[i, j] = cost[i - 1, j - 1] + options[best, np.arange(len(i))]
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

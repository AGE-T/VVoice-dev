"""Cuts a recording into pieces that Canary can take in one go."""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
MAX_CHUNK_S = 25.0
# Kept around detected speech, so that soft first and last sounds are not lost.
PAD_S = 0.2


def quietest_cut(audio: np.ndarray, start: int, end: int) -> int:
    """The quietest moment in the last third of audio[start:end]."""
    frame = SAMPLE_RATE // 20
    low = start + (end - start) * 2 // 3
    count = (end - low) // frame
    if count < 1:
        return end
    energy = np.square(audio[low:low + count * frame]).reshape(count, frame).mean(axis=1)
    return low + int(np.argmin(energy)) * frame + frame // 2


def make_chunks(audio: np.ndarray, speech: list[tuple[float, float]] | None) -> list[tuple[int, int]]:
    """(start, end) samples; ordered, never overlapping, at most MAX_CHUNK_S long.

    Neighbouring speech is joined while it fits: context makes the text better.
    """
    total, limit = len(audio), int(MAX_CHUNK_S * SAMPLE_RATE)
    if speech is None:
        speech = [(0.0, total / SAMPLE_RATE)]
    chunks: list[list[int]] = []
    previous_end = 0
    for a, b in speech:
        start = max(previous_end, int((a - PAD_S) * SAMPLE_RATE))
        end = min(total, int((b + PAD_S) * SAMPLE_RATE))
        while end - start > limit:
            cut = quietest_cut(audio, start, start + limit)
            chunks.append([start, cut])
            start = cut
        if end <= start:
            continue
        if chunks and end - chunks[-1][0] <= limit:
            chunks[-1][1] = end
        else:
            chunks.append([start, end])
        previous_end = end
    return [(a, b) for a, b in chunks]

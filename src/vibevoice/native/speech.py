"""Finds the parts with speech (Silero VAD, MIT license)."""
from __future__ import annotations

import numpy as np

RATE = 16000
WINDOW = 512
CONTEXT = 64
THRESHOLD = 0.5
MIN_SILENCE_S = 0.5
MIN_SPEECH_S = 0.25
PAD = 480                      # samples kept around speech


def probabilities(audio: np.ndarray, session, check=lambda: None) -> np.ndarray:
    count = -(-len(audio) // WINDOW)
    padded = np.zeros(CONTEXT + count * WINDOW, np.float32)
    padded[CONTEXT:CONTEXT + len(audio)] = audio
    state = np.zeros((2, 1, 128), np.float32)
    rate = np.array(RATE, np.int64)
    result = np.zeros(count, np.float32)
    for i in range(count):
        if i % 2000 == 0:
            check()
        piece = padded[None, i * WINDOW:i * WINDOW + CONTEXT + WINDOW]
        out, state = session.run(None, {"input": piece, "state": state, "sr": rate})
        result[i] = out[0, 0]
    return result


def find_speech(audio: np.ndarray, session, check=lambda: None) -> list[tuple[float, float]]:
    """(start, end) in seconds. The rules are those of Silero's own code."""
    total = len(audio)
    found: list[list[int]] = []
    start = silence = None
    for i, p in enumerate(probabilities(audio, session, check)):
        at = i * WINDOW
        if p >= THRESHOLD:
            silence = None
            if start is None:
                start = at
        elif start is not None and p < THRESHOLD - 0.15 or silence is not None:
            if silence is None:
                silence = at
            if p < THRESHOLD - 0.15 and at - silence >= MIN_SILENCE_S * RATE:
                if silence - start > MIN_SPEECH_S * RATE:
                    found.append([start, silence])
                start = silence = None
    if start is not None and total - start > MIN_SPEECH_S * RATE:
        found.append([start, total])

    for i, part in enumerate(found):
        if i == 0:
            part[0] = max(0, part[0] - PAD)
        if i == len(found) - 1:
            part[1] = min(total, part[1] + PAD)
            continue
        following = found[i + 1]
        gap = following[0] - part[1]
        part[1] += min(PAD, gap // 2)
        following[0] -= min(PAD, gap // 2)
    seconds = total / RATE
    return [(max(round(a / RATE, 1), 0.0), min(round(b / RATE, 1), seconds)) for a, b in found]

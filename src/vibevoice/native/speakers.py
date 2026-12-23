"""Who speaks when: pyannote speaker-diarization-3.1 without PyTorch.

The steps, the settings and the two networks are pyannote's (MIT license; the
voice network is WeSpeaker's, CC-BY-4.0). Two things are computed once instead
of many times: the sound features, and the voice network, which pyannote runs
again for every speaker of the same piece of sound.
"""
from __future__ import annotations

import numpy as np

RATE = 16000
PIECE = 10 * RATE              # the networks look at 10 s, every second
PIECE_FRAMES = 589
FRAME_S, FRAME_LONG_S = 0.016875, 0.0619375
SOUND_FRAMES = 998             # of 10 ms in a piece
VOICE_FRAMES = 125
THRESHOLD = 0.7045654963945799
MIN_CLUSTER = 12
MIN_OWN_FRAMES = 2             # fewer than this say nothing about a voice
BATCH = 32
# What the seven classes of the network mean for its three local speakers.
CLASSES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                    [1, 1, 0], [1, 0, 1], [0, 1, 1]], np.float32)


# ── The networks ────────────────────────────────────────────────────
def who_is_active(audio, session, progress) -> np.ndarray:
    """(pieces, frames, 3): which local speakers talk."""
    count = 1 + max(0, -(-(len(audio) - PIECE) // RATE))
    sound = np.pad(audio, (0, (count - 1) * RATE + PIECE - len(audio)))
    active = np.zeros((count, PIECE_FRAMES, 3), np.float32)
    batch = np.zeros((BATCH, PIECE), np.float32)
    for i in range(0, count, BATCH):
        n = min(BATCH, count - i)
        for k in range(n):
            batch[k] = sound[(i + k) * RATE:(i + k) * RATE + PIECE]
        classes = session.run(None, {"sound": batch})[0][:n]
        active[i:i + n] = CLASSES[classes.argmax(-1)]
        progress((i + n) / count * 0.3)
    return active


def sound_features(audio, mel) -> np.ndarray:
    """The 80 band features (Kaldi's "fbank") the voice network expects."""
    from .runtime import frames
    window = np.hamming(400).astype(np.float32)
    pieces = frames(audio, 400, 160)
    result = np.empty((len(pieces), 80), np.float32)
    for i in range(0, len(pieces), 4096):
        x = pieces[i:i + 4096] * np.float32(32768)
        x = x - x.mean(1, keepdims=True)
        x = np.concatenate([x[:, :1] * np.float32(0.03), x[:, 1:] - np.float32(0.97) * x[:, :-1]], 1)
        power = np.abs(np.fft.rfft(x * window, 512, axis=1)).astype(np.float32) ** 2
        result[i:i + 4096] = np.log(np.maximum(power @ mel.T, 1.1920929e-07))
    return result


def voices(audio, active, session, mel, progress) -> np.ndarray:
    """(pieces, 3, 256): a voice print for each local speaker."""
    count = len(active)
    sound = np.pad(audio, (0, (count - 1) * RATE + PIECE - len(audio)))
    features = sound_features(sound, mel)
    alone = active * (active.sum(2, keepdims=True) < 2)
    use_alone = alone.sum(1, keepdims=True) > MIN_OWN_FRAMES
    used = np.where(use_alone, alone, active).transpose(0, 2, 1)
    used = used[:, :, np.arange(VOICE_FRAMES) * PIECE_FRAMES // VOICE_FRAMES]
    result = np.empty((count, 3, 256), np.float32)
    f = np.zeros((BATCH, SOUND_FRAMES, 80), np.float32)
    w = np.zeros((BATCH, 3, VOICE_FRAMES), np.float32)
    for i in range(0, count, BATCH):
        n = min(BATCH, count - i)
        for k in range(n):
            f[k] = features[(i + k) * 100:(i + k) * 100 + SOUND_FRAMES]
        f[:n] -= f[:n].mean(1, keepdims=True)
        w[:n] = used[i:i + n]
        result[i:i + n] = session.run(None, {"fbank": f, "weights": w})[0][:n]
        progress(0.3 + (i + n) / count * 0.6)
    return result


# ── Grouping the voice prints ───────────────────────────────────────
def group(prints: np.ndarray, at_least: int, at_most: int) -> np.ndarray:
    """A group number for each voice print."""
    from scipy.cluster.hierarchy import fcluster, linkage
    total = len(prints)
    if total == 1:
        return np.zeros(1, int)
    smallest = min(MIN_CLUSTER, max(1, round(0.1 * total)))
    prints = prints / np.maximum(np.linalg.norm(prints, axis=-1, keepdims=True), 1e-12)
    tree = linkage(prints, method="centroid", metric="euclidean")

    def cut(tree, threshold):
        groups = fcluster(tree, threshold, criterion="distance") - 1
        names, sizes = np.unique(groups, return_counts=True)
        return groups, names[sizes >= smallest], names[sizes < smallest]

    groups, large, small = cut(tree, THRESHOLD)
    wanted = min(max(len(large), at_least), at_most)
    if len(large) != wanted:
        # Undo or do merges, the ones nearest to the threshold first.
        by_order = tree.copy()
        by_order[:, 2] = np.arange(total - 1)
        best, best_count = total - 1, 1
        for step in np.argsort(np.abs(tree[:, 2] - THRESHOLD)):
            if by_order[step, 3] < smallest:
                continue
            groups, large, small = cut(by_order, step)
            if abs(len(large) - wanted) < abs(best_count - wanted):
                best, best_count = step, len(large)
            if len(large) == wanted:
                break
        if best_count != wanted:
            groups, large, small = cut(by_order, best)
    if not len(large):
        return np.zeros(total, int)
    if len(small):
        from scipy.spatial.distance import cdist
        centre = lambda names: np.stack([prints[groups == name].mean(0) for name in names])
        nearest = cdist(centre(large), centre(small), "cosine").argmin(0)
        for name, k in zip(small, nearest):
            groups[groups == name] = large[k]
    return np.unique(groups, return_inverse=True)[1].reshape(-1)


def assign(active, prints, at_least, at_most) -> np.ndarray:
    """(pieces, 3): the speaker behind each local speaker, -2 for nobody."""
    alone = (active * (active.sum(2, keepdims=True) == 1)).sum(1)
    good = (alone >= 0.2 * PIECE_FRAMES) & ~np.isnan(prints).any(2)
    clear = prints[good]
    if len(clear) == 0 or min(at_most, len(clear)) < 2:
        speakers = np.zeros(active.shape[::2], int)
    else:
        from scipy.spatial.distance import cdist
        groups = group(clear, min(at_least, len(clear)), min(at_most, len(clear)))
        centres = np.stack([clear[groups == k].mean(0) for k in range(groups.max() + 1)])
        distance = cdist(prints.reshape(-1, prints.shape[-1]), centres, "cosine")
        speakers = (2 - distance).argmax(1).reshape(active.shape[::2])
    speakers[active.sum(1) == 0] = -2
    return speakers


# ── Back to one time line ───────────────────────────────────────────
def turns(active, speakers, at_most) -> list[tuple[float, float, int]]:
    count = len(active)
    first = np.rint(np.arange(count) / FRAME_S).astype(int)
    total = int(np.rint((10 + count - 1) / FRAME_S)) + 1
    talking, seen = np.zeros(total, np.float32), np.zeros(total, np.float32)
    score = np.zeros((total, max(speakers.max() + 1, 1)), np.float32)
    for piece, at, who in zip(active, first, speakers):
        there = slice(at, at + PIECE_FRAMES)
        talking[there] += piece.sum(1)
        seen[there] += 1
        for k in np.unique(who):
            if k != -2:
                score[there, k] += piece[:, who == k].max(1)
    together = np.rint(talking / np.maximum(seen, 1e-12)).astype(int)
    together = np.minimum(together, at_most).astype(int)
    if score.shape[1] < together.max():
        score = np.pad(score, ((0, 0), (0, together.max() - score.shape[1])))
    order = np.argsort(-score, axis=-1)
    on = np.zeros(score.shape, bool)
    np.put_along_axis(on, order, np.arange(score.shape[1]) < together[:, None], 1)

    result = []
    middle = np.arange(total) * FRAME_S + FRAME_LONG_S / 2
    names = [k for k in range(on.shape[1]) if on[:, k].any()]
    for name, k in enumerate(names):
        edges = np.flatnonzero(np.diff(on[:, k].astype(np.int8), prepend=0, append=0))
        for a, b in edges.reshape(-1, 2):
            result.append((float(middle[a]), float(middle[min(b, total - 1)]), name))
    return sorted(result)


def diarize(audio: np.ndarray, segmentation, embedding, mel, at_least: int = 1, at_most: int | None = None,
            progress=lambda part: None) -> list[tuple[float, float, int]]:
    """(start, end, speaker number) of every turn; `progress` may raise to stop."""
    at_most = at_most or 10 ** 6
    active = who_is_active(audio, segmentation, progress)
    if not active.any():
        return []
    prints = voices(audio, active, embedding, mel, progress)
    return turns(active, assign(active, prints, at_least, at_most), at_most)

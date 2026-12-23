"""Turns a list of timed words into sentence-sized segments."""
from __future__ import annotations

from .pipeline_types_bridge import TranscriptSegment

# A segment ends at a sentence end, at a pause, or when it gets long.
PAUSE_S = 0.8
MAX_S = 12.0


def segments_from_words(words: list[dict], language: str | None) -> list[TranscriptSegment]:
    """`words` are dicts with text, start, end and confidence (or None).

    Short segments matter: each one can carry only one speaker label.
    """
    segments: list[TranscriptSegment] = []
    current: list[dict] = []

    def flush() -> None:
        if not current:
            return
        known = [w["confidence"] for w in current if w["confidence"] is not None]
        segments.append(TranscriptSegment(
            text=" ".join(w["text"] for w in current),
            start=current[0]["start"], end=current[-1]["end"], words=list(current),
            language=language, confidence=sum(known) / len(known) if known else None,
        ))
        current.clear()

    for word in words:
        if current and (word["start"] - current[-1]["end"] > PAUSE_S
                        or word["end"] - current[0]["start"] > MAX_S):
            flush()
        current.append(word)
        if word["text"].rstrip("\"'”’»)").endswith((".", "!", "?", "…")):
            flush()
    flush()
    return segments

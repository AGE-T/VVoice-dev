"""VibeVoice Studio — Pass-through Speaker Engine

Fallback speaker engine — used when PyannoteSpeakerEngine fails to load
(missing HF token, missing pyannote.audio package, or model load failure).
Assigns "Speaker 1" to all segments — diarization is NOT active.
The UI MUST display a clear warning when this fallback is used.
"""
from __future__ import annotations
from typing import Optional
import numpy as np

from ..types import TranscriptSegment, EngineInfo, CancelToken
from ..engines import SpeakerEngine


class PassthroughSpeakerEngine(SpeakerEngine):
    """No-op speaker: assigns "Speaker 1" to all segments."""

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            name="Pass-through Speaker",
            version="1.0",
            device="cpu",
            supports_batch=True,
            supports_streaming=False,
            supports_hungarian=True,
        )

    def initialize(self) -> None:
        pass

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def is_ready(self) -> bool:
        return True

    def diarize(self, segments: list[TranscriptSegment],
                audio: np.ndarray, sample_rate: int,
                cancel: Optional[CancelToken] = None) -> None:
        """Assign "Speaker 1" to all segments (in-place)."""
        for seg in segments:
            if seg.speaker is None:
                seg.speaker = "Speaker 1"

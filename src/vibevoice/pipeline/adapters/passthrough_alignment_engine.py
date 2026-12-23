"""VibeVoice Studio — Pass-through Alignment Engine

Fallback alignment engine — used when Wav2Vec2AlignmentEngine fails to load.
Keeps ASR-provided timestamps as-is (no word-level refinement).
"""
from __future__ import annotations
from typing import Optional
import numpy as np

from ..types import TranscriptSegment, EngineInfo, CancelToken
from ..engines import AlignmentEngine


class PassthroughAlignmentEngine(AlignmentEngine):
    """No-op alignment: keeps ASR timestamps as-is."""

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            name="Pass-through Alignment",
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

    def align(self, segments: list[TranscriptSegment],
              audio: np.ndarray, sample_rate: int,
              cancel: Optional[CancelToken] = None) -> None:
        """No-op: segments already have timestamps from ASR."""
        pass  # Enrich in-place — but we have nothing to add in v1.0

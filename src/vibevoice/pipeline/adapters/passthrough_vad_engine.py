"""VibeVoice Studio — Pass-through VAD Engine

Fallback VAD engine — used when SileroVadEngine fails to load
(missing torch, network error, or model load failure).
Treats the entire audio as one speech segment — no silence filtering.
"""
from __future__ import annotations
from typing import Optional
import numpy as np

from ..types import EngineInfo, CancelToken
from ..engines import VadEngine


class PassthroughVadEngine(VadEngine):
    """No-op VAD: treats the entire audio as speech."""

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            name="Pass-through VAD",
            version="1.0",
            device="cpu",
            supports_batch=True,
            supports_streaming=True,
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

    def detect(self, audio: np.ndarray, sample_rate: int,
               cancel: Optional[CancelToken] = None) -> list[tuple[float, float]]:
        """Return the entire audio as one speech segment."""
        duration = len(audio) / sample_rate
        return [(0.0, duration)]

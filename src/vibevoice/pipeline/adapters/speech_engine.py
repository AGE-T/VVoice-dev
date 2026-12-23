"""Finds speech in the recording (Silero VAD)."""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..engines import EngineLoadError, EngineRuntimeError, VadEngine
from ..types import CancelToken, EngineInfo


class SileroVadEngine(VadEngine):
    def __init__(self) -> None:
        self._session = None

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(name="Silero VAD", version="5", device="cpu", supports_hungarian=True)

    def initialize(self) -> None:
        pass

    def load(self) -> None:
        from ...native.runtime import open_model
        try:
            # Tiny steps one after the other: the processor is faster at that.
            self._session = self._session or open_model("silero_vad.onnx", gpu=False)
        except Exception as e:
            raise EngineLoadError(f"Could not load Silero VAD: {e}") from e

    def unload(self) -> None:
        self._session = None

    def is_ready(self) -> bool:
        return self._session is not None

    def detect(self, audio: np.ndarray, sample_rate: int,
               cancel: Optional[CancelToken] = None) -> list[tuple[float, float]]:
        """(start, end) of the parts with speech, in seconds."""
        from ...native import speech

        def check() -> None:
            if cancel and cancel.is_cancelled:
                raise RuntimeError("Cancelled")

        if not self.is_ready():
            raise EngineRuntimeError("Silero VAD is not loaded. Call load() first.")
        if sample_rate != speech.RATE:
            raise EngineRuntimeError("The sound has to be 16 kHz.")
        # Nothing found may be a mistake: then the speech model hears everything.
        return (speech.find_speech(np.asarray(audio, np.float32), self._session, check)
                or [(0.0, len(audio) / sample_rate)])

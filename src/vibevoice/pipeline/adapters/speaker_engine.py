"""Says for every word and segment who speaks (pyannote 3.1, see native/speakers.py)."""
from __future__ import annotations

import logging
import threading
from collections import Counter
from typing import Optional

import numpy as np

from ..engines import EngineLoadError, EngineRuntimeError, SpeakerEngine
from ..types import CancelToken, EngineInfo, TranscriptSegment

logger = logging.getLogger(__name__)


class _Turns:
    """Finds the speaker of a moment."""

    def __init__(self, turns: list[tuple[float, float, int]]) -> None:
        self.start = np.array([t[0] for t in turns])
        self.end = np.array([t[1] for t in turns])
        # Who speaks first is Speaker 1.
        order = {number: i for i, number in enumerate(dict.fromkeys(t[2] for t in turns), 1)}
        self.name = [f"Speaker {order[t[2]]}" for t in turns]

    def speaker(self, start: float, end: float) -> str:
        """Who speaks in the middle; else who speaks the most; else the nearest."""
        middle = (start + end) / 2
        inside = (self.start <= middle) & (middle <= self.end)
        if inside.any():
            return self.name[int(inside.argmax())]
        shared = np.minimum(end, self.end) - np.maximum(start, self.start)
        if shared.max() > 0:
            return self.name[int(shared.argmax())]
        return self.name[int(np.abs(self.start - middle).argmin())]


class PyannoteSpeakerEngine(SpeakerEngine):
    def __init__(self) -> None:
        self._min_speakers: Optional[int] = None       # None: no limit
        self._max_speakers: Optional[int] = None
        self._models = None
        self._run_lock = threading.Lock()

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(name="Pyannote 3.1", version="3.1", device="gpu", supports_hungarian=True)

    def initialize(self) -> None:
        pass

    def load(self) -> None:
        if self._models is not None:
            return
        from ...native import speakers
        from ...native.runtime import models_folder, open_model
        try:
            self._models = (open_model("speakers/segmentation.onnx", b=speakers.BATCH),
                            open_model("speakers/embedding.onnx", b=speakers.BATCH),
                            np.load(models_folder() / "speakers" / "mel.npy"))
        except Exception as e:
            raise EngineLoadError(f"Could not load the speaker recognition: {e}") from e

    def unload(self) -> None:
        self._models = None

    def is_ready(self) -> bool:
        return self._models is not None

    def diarize(self, segments: list[TranscriptSegment], audio: np.ndarray, sample_rate: int,
                cancel: Optional[CancelToken] = None) -> None:
        """Fills in the speaker of the segments and of their words; changes nothing else."""
        from ...native import speakers

        def check(_part: float = 0.0) -> None:
            if cancel and cancel.is_cancelled:
                raise RuntimeError("Cancelled")

        if not self.is_ready():
            raise EngineRuntimeError("The speaker recognition is not loaded. Call load() first.")
        check()
        if not segments:
            return
        if sample_rate != speakers.RATE:
            raise EngineRuntimeError("The sound has to be 16 kHz.")
        with self._run_lock:
            found = speakers.diarize(np.asarray(audio, np.float32), *self._models,
                                     at_least=self._min_speakers or 1, at_most=self._max_speakers,
                                     progress=check)
        logger.info("Speakers: %d in %d turns", len({t[2] for t in found}), len(found))
        if not found:
            for seg in segments:
                seg.speaker = seg.speaker or "Speaker 1"
            return
        turns = _Turns(found)
        for seg in segments:
            check()
            for word in seg.words or []:
                word["speaker"] = turns.speaker(float(word.get("start", 0.0)), float(word.get("end", 0.0)))
            # The speaker of most words; of equals the one who is first.
            seg.speaker = (Counter(w["speaker"] for w in seg.words).most_common(1)[0][0]
                           if seg.words else turns.speaker(seg.start, seg.end))

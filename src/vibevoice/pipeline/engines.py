"""
VibeVoice Studio — Engine Base Interfaces & Error Hierarchy

All engines implement these interfaces. The pipeline orchestrator calls
these methods — it never accesses model-specific code directly.

Engine Lifecycle (consistent across all engines):
    1. initialize()  — configure, validate dependencies
    2. load()        — load model into memory/GPU
    3. is_ready()    — check if loaded
    4. process()     — run inference
    5. unload()      — free memory

No engine ever directly invokes another engine.
The Pipeline Orchestrator is the only coordinator.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np

from .types import (
    AudioChunk, TranscriptSegment, AsrOptions,
    EngineInfo, EngineCapabilities, CancelToken, PipelineProgress,
)


# ─── Structured Error Hierarchy ───────────────────────────────────────

class EngineError(Exception):
    """Base class for all engine errors."""


class EngineLoadError(EngineError):
    """Failed to load the model (missing files, OOM, incompatible GPU)."""


class EngineRuntimeError(EngineError):
    """Runtime inference failure (shape mismatch, CUDA error, etc.)."""


class ModelMissingError(EngineLoadError):
    """Model files not found in cache. User needs to download first."""


class UnsupportedLanguageError(EngineError):
    """The engine doesn't support the requested language."""


# ─── Engine Base ──────────────────────────────────────────────────────

class Engine(ABC):
    """Base class for all engines.

    Lifecycle: initialize() → load() → is_ready() → process() → unload()
    """

    @property
    @abstractmethod
    def info(self) -> EngineInfo:
        """Engine metadata for UI display and diagnostics."""
        ...

    @abstractmethod
    def initialize(self) -> None:
        """Configure the engine, validate dependencies.
        Called once at startup. Does NOT load the model."""
        ...

    @abstractmethod
    def load(self) -> None:
        """Load the model into memory/GPU.
        Raises EngineLoadError on failure."""
        ...

    @abstractmethod
    def unload(self) -> None:
        """Unload the model, free memory/GPU. Safe to call when already unloaded."""
        ...

    @abstractmethod
    def is_ready(self) -> bool:
        """Whether the model is loaded and ready for inference."""
        ...


# ─── Processing Engines ───────────────────────────────────────────────

class VadEngine(Engine):
    """Voice Activity Detection — detects speech segments in audio."""

    @abstractmethod
    def detect(self, audio: np.ndarray, sample_rate: int,
               cancel: Optional[CancelToken] = None) -> list[tuple[float, float]]:
        """Detect speech segments.

        Returns: List of (start_seconds, end_seconds) tuples.
        Raises EngineRuntimeError on failure.
        """
        ...


class AsrEngine(Engine):
    """Automatic Speech Recognition — converts speech to text.

    This interface is completely model-agnostic. Whisper, Qwen3, etc. are all
    implementations. The pipeline never depends on model-specific concepts.
    (MOSS was removed in V2.1 — FasterWhisperAsrEngine is the only impl now.)

    V2.2 (ModularASR-Registry-Capabilities): every ASR engine now also declares
    its capabilities via the abstract `capabilities` property. The UI reacts to
    these capability flags, NOT to engine names — so adding a new engine (e.g.
    CrisperWhisper) doesn't require touching UI code, just declaring the right
    capability set at registration time.
    """

    @property
    @abstractmethod
    def capabilities(self) -> EngineCapabilities:
        """Declare this engine's capabilities. The UI reacts to these.

        Each concrete ASR engine returns its EngineCapabilities instance. The
        EngineRegistry uses this to drive capability-based UI (show/hide the
        hotwords field, the translate option, the longform toggle, etc.).
        """
        ...

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sample_rate: int,
                   options: AsrOptions,
                   cancel: Optional[CancelToken] = None) -> list[TranscriptSegment]:
        """Transcribe audio to text segments.

        Returns: List of TranscriptSegment with text + approximate timestamps.
        The segments are MUTABLE — later stages enrich them in-place.
        Raises EngineRuntimeError on failure.
        Raises UnsupportedLanguageError if language not supported.
        """
        ...


class AlignmentEngine(Engine):
    """Forced Alignment — refines timestamps to word-level precision.

    Enriches TranscriptSegment objects IN-PLACE (mutable, no copies).
    """

    @abstractmethod
    def align(self, segments: list[TranscriptSegment],
              audio: np.ndarray, sample_rate: int,
              cancel: Optional[CancelToken] = None) -> None:
        """Align text segments to precise audio timestamps.

        Modifies segments IN-PLACE: updates start, end, and words fields.
        Does NOT return a new list — the input list is enriched.

        Raises EngineRuntimeError on failure.
        """
        ...


class SpeakerEngine(Engine):
    """Speaker Diarization — assigns speaker labels to segments.

    Enriches TranscriptSegment objects IN-PLACE (mutable, no copies).
    """

    @abstractmethod
    def diarize(self, segments: list[TranscriptSegment],
                audio: np.ndarray, sample_rate: int,
                cancel: Optional[CancelToken] = None) -> None:
        """Assign speaker labels to segments.

        Modifies segments IN-PLACE: updates the speaker field.
        Does NOT return a new list — the input list is enriched.

        Raises EngineRuntimeError on failure.
        """
        ...


class ExportEngine(Engine):
    """Export — converts transcript to file formats."""

    @abstractmethod
    def export(self, segments: list[TranscriptSegment],
               full_text: str, fmt: str) -> str:
        """Export transcript to the given format.

        Returns: File contents as string (or path for binary formats).
        """
        ...

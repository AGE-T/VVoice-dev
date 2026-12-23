"""
VibeVoice Studio — ASR Adapter Interface (Python)

This module is the Python mirror of the TypeScript `AsrAdapter` interface in
`src/lib/vibevoice/asr/types.ts`. Every speech recognition engine — whether
it runs locally (PyTorch) or via a cloud API — must
implement this abstract base class.

The GUI communicates ONLY with the Model Manager, which talks to adapters.
Model-specific logic must never leak into the GUI.

Adding a new model requires only:
  1. a new adapter implementing `AsrAdapter`
  2. metadata in the model registry (`models.py`)

No GUI changes.

This mirrors the TypeScript architecture so the web and native builds share
the same design patterns and can evolve in parallel.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional


class AsrEngineId(str, Enum):
    """Engine families."""

    CANARY = "canary"


class AsrAdapterState(str, Enum):
    """Lifecycle states every adapter reports."""

    UNLOADED = "unloaded"
    DOWNLOADING = "downloading"
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"


@dataclass
class AsrModelMeta:
    """Metadata describing a model (used by the registry + UI)."""

    id: str
    name: str
    description: str
    engine: AsrEngineId
    size_bytes: int  # 0 for cloud/streaming models
    quantization: str  # e.g. "INT8", "FP16", "cloud"
    available: bool  # whether this model can run in the current environment
    offline: bool  # whether the model runs offline (no network after download)
    languages: list[str] = field(default_factory=lambda: ["auto"])
    gated: bool = False  # whether the HF repo requires authentication/token
    hf_repo_id: str = ""  # the actual HuggingFace repo id (may differ from id)
    # Engine capability flags — let the UI know what features each model offers.
    supports_diarization: bool = False
    supports_hotwords: bool = False
    supports_translate: bool = False
    supports_word_timestamps: bool = False

    @property
    def size_gb(self) -> float:
        return self.size_bytes / (1024**3)


@dataclass
class AsrSegment:
    """A time-aligned transcript segment produced by an adapter."""

    start: float  # seconds
    end: float  # seconds
    text: str
    speaker: Optional[str] = None


@dataclass
class AsrTranscribeOptions:
    """Options passed to every transcription call."""

    language: str = "auto"  # "auto" defers to automatic detection
    hotwords: str = ""  # comma/newline separated terms to bias recognition
    diarization: bool = False  # whether to attempt speaker diarization
    # Cancellation token — set this to cancel a running transcription.
    cancel_token: Optional[Callable[[], bool]] = None
    # Optional progress callback (0–100) for upload/decode phases.
    on_progress: Optional[Callable[[float], None]] = None

    task: str = "transcribe"  # "transcribe" | "translate"


@dataclass
class AsrTranscribeResult:
    """The result returned by every adapter after a successful transcription."""

    text: str
    language: Optional[str] = None
    segments: list[AsrSegment] = field(default_factory=list)
    confidence: Optional[float] = None


@dataclass
class AsrLoadStage:
    """A coarse stage reported during `load()`, for UI progress feedback."""

    index: int  # 0-based index of the current stage
    total: int  # total number of stages
    label: str  # human-readable label, e.g. "Loading weights…"
    progress: float  # 0–100 progress within the current stage


class AsrAdapter(abc.ABC):
    """
    The contract every ASR engine must implement. The GUI talks to this and
    ONLY this — never to a concrete adapter or model directly.

    This abstract base class mirrors the TypeScript `AsrAdapter` interface
    in `src/lib/vibevoice/asr/types.ts`.
    """

    @property
    @abc.abstractmethod
    def meta(self) -> AsrModelMeta:
        """The model metadata this adapter serves."""
        ...

    @abc.abstractmethod
    def get_state(self) -> AsrAdapterState:
        """Current lifecycle state of the adapter."""
        ...

    @abc.abstractmethod
    async def load(
        self,
        on_progress: Optional[Callable[[AsrLoadStage], None]] = None,
    ) -> None:
        """
        Download + load the model so the adapter becomes ready for inference.
        Reports progress via the callback. Resolves once `get_state() == READY`.
        Must be idempotent — calling load() on an already-ready adapter is a no-op.
        """
        ...

    @abc.abstractmethod
    async def unload(self) -> None:
        """Unload the model, freeing memory. Safe to call when already unloaded."""
        ...

    @abc.abstractmethod
    async def transcribe(
        self,
        audio_path: str,
        options: AsrTranscribeOptions,
    ) -> AsrTranscribeResult:
        """
        Transcribe an audio file. Raises on failure (caller handles errors).
        The adapter MUST respect `options.cancel_token` for cancellation.
        """
        ...

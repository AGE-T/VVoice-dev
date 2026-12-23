"""
VibeVoice Studio — ASR Adapter Interface (Python)

This module is the Python mirror of the TypeScript `AsrAdapter` interface in
`src/lib/vibevoice/asr/types.ts`. Every speech recognition engine — whether
it runs locally (PyTorch/Whisper, Parakeet, …) or via a cloud API — must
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
    """Engine families supported by the adapter layer.

    NOTE: The ``MOSS`` member was removed in V2.1 (RemoveMOSS-Complete) when
    the MOSS engine was deleted. Only the Whisper engine is used at runtime.

    V2.3 (CrisperWhisper-Engine): ``CRISPER_WHISPER`` was added for the
    CrisperWhisper 2.0 backend (verbatim/intended modes, supervised
    cross-attention word timestamps). It is registered alongside
    ``WHISPER`` (faster-whisper) in the ``AsrEngineRegistry``.
    """

    VIBEVOICE = "vibevoice"
    WHISPER = "whisper"
    CRISPER_WHISPER = "crisper_whisper"
    PARAKEET = "parakeet"
    CANARY = "canary"
    MOONSHINE = "moonshine"
    OWSM = "owsm"
    ZAI_CLOUD = "zai-cloud"
    ARK_ASR = "ark-asr"
    QWEN3_ASR = "qwen3-asr"
    FUN_ASR = "fun-asr"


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

    # Whisper-family advanced options. These are ignored by engines that do
    # not understand them (the model manager / adapter selects what to use).
    task: str = "transcribe"  # "transcribe" | "translate"
    beam_size: int = 1
    temperature: str = "0.0,0.2,0.4,0.6,0.8,1.0"  # comma-separated fallback ladder
    chunk_length_s: int = 30
    batch_size: int = 1
    word_timestamps: bool = False
    condition_on_prev_tokens: bool = False
    compression_ratio_threshold: float = 1.35
    no_speech_threshold: float = 0.6
    logprob_threshold: float = -1.0
    max_new_tokens: int = 400  # Whisper max_target_positions is 448; leave room for prompt tokens

    # NOTE: MOSS-family advanced options (moss_max_new_tokens, moss_num_beams,
    # moss_do_sample, moss_temperature, moss_top_k, moss_top_p,
    # moss_repetition_penalty, moss_include_timestamps, moss_include_speakers)
    # were removed in V2.1 (RemoveMOSS-Complete) along with the MOSS engine.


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

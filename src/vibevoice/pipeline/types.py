"""
VibeVoice Studio — Shared Domain Model

Core types shared across all pipeline engines.

Design principle: TranscriptSegment is a mutable object that is progressively
enriched throughout the pipeline — no unnecessary copies between stages.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional
import numpy as np


# ─── Audio types ──────────────────────────────────────────────────────

@dataclass
class AudioChunk:
    """A chunk of audio data. Flows through: Preprocessor → VAD → ASR."""
    samples: np.ndarray       # (N,) float32, mono
    sample_rate: int          # typically 16000
    start_time: float = 0.0
    end_time: float = 0.0


# ─── Segment type (mutable, progressively enriched) ───────────────────

@dataclass
class TranscriptSegment:
    """A single transcript segment that gains information through the pipeline.

    This is an INTENTIONALLY MUTABLE object. Each stage enriches it in-place
    instead of creating a new copy. This avoids unnecessary object allocation
    for long recordings with hundreds of segments.

    After ASR:        text, start (approx), end (approx), language, confidence
    After Speaker:    speaker
    """
    text: str
    start: float = 0.0
    end: float = 0.0
    speaker: Optional[str] = None
    words: list[dict] = field(default_factory=list)
    language: Optional[str] = None
    confidence: Optional[float] = None  # 0.0-1.0, from ASR engine


# ─── Processing metadata ──────────────────────────────────────────────

@dataclass
class ConversationMetadata:
    """Processing metadata. Not user-facing content.

    Stored alongside the Conversation so downstream consumers (export, history,
    UI) can read engine/timing info without poking into the Conversation itself.
    Diagnostics (consistency issues, etc.) are NOT stored here — they go to logs.
    """
    source_file: str = ""
    duration_seconds: float = 0.0
    processing_seconds: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    engine_name: str = ""
    language: Optional[str] = None
    stage_timings: dict = field(default_factory=dict)
    schema_version: str = "1.0"


# ─── Conversation (the structured transcript container) ───────────────

@dataclass
class Conversation:
    """The complete, structured transcript.

    This is the canonical container that flows out of the pipeline. It bundles
    the user-facing content (segments + full_text) with processing metadata
    (ConversationMetadata). Diagnostics are NOT stored here — they are emitted
    to logs only.

    `Transcript` is kept as an alias for backwards compatibility with code that
    hasn't been updated yet.
    """
    segments: list[TranscriptSegment] = field(default_factory=list)
    full_text: str = ""
    metadata: ConversationMetadata = field(default_factory=ConversationMetadata)

    # ── Derived properties (computed on demand, not stored) ──────────────
    @property
    def speakers(self) -> list[str]:
        """Unique list of speaker labels (excluding None), in order of appearance."""
        seen: list[str] = []
        for seg in self.segments:
            if seg.speaker and seg.speaker not in seen:
                seen.append(seg.speaker)
        return seen

    @property
    def has_speakers(self) -> bool:
        """True if any segment has a non-None speaker label."""
        return any(seg.speaker for seg in self.segments)

    @property
    def full_text_with_speakers(self) -> str:
        """Plain-text rendering with [Speaker N] prefixes where available."""
        parts: list[str] = []
        for seg in self.segments:
            if not seg.text:
                continue
            if seg.speaker:
                parts.append(f"[{seg.speaker}] {seg.text}")
            else:
                parts.append(seg.text)
        return " ".join(parts).strip()

    @property
    def char_count(self) -> int:
        return len(self.full_text)

    @property
    def word_count(self) -> int:
        return len(self.full_text.split())

    @property
    def segment_count(self) -> int:
        return len(self.segments)

    # ── Backwards-compat shims for old Transcript flat fields ────────────
    # These delegate to metadata so old code like `transcript.engine_name`
    # keeps working without modification.
    @property
    def duration_seconds(self) -> float:
        return self.metadata.duration_seconds

    @duration_seconds.setter
    def duration_seconds(self, value: float) -> None:
        self.metadata.duration_seconds = value

    @property
    def processing_seconds(self) -> float:
        return self.metadata.processing_seconds

    @processing_seconds.setter
    def processing_seconds(self, value: float) -> None:
        self.metadata.processing_seconds = value

    @property
    def created_at(self) -> str:
        return self.metadata.created_at

    @created_at.setter
    def created_at(self, value: str) -> None:
        self.metadata.created_at = value

    @property
    def engine_name(self) -> str:
        return self.metadata.engine_name

    @engine_name.setter
    def engine_name(self, value: str) -> None:
        self.metadata.engine_name = value

    @property
    def source_file(self) -> str:
        return self.metadata.source_file

    @source_file.setter
    def source_file(self, value: str) -> None:
        self.metadata.source_file = value

    @property
    def language(self) -> Optional[str]:
        return self.metadata.language

    @language.setter
    def language(self, value: Optional[str]) -> None:
        self.metadata.language = value

    @property
    def stage_timings(self) -> dict:
        return self.metadata.stage_timings

    @stage_timings.setter
    def stage_timings(self, value: dict) -> None:
        self.metadata.stage_timings = value


# Backwards-compat alias: `Transcript` is still `Conversation`.
Transcript = Conversation


# ─── ASR Options ──────────────────────────────────────────────────────

@dataclass
class AsrOptions:
    """Model-agnostic ASR options. Extended in future without breaking interface.

    M2 wiring: advanced transcription options flow from the UI → PipelineWorker →
    AsrOptions → FasterWhisperAsrEngine.transcribe(). Defaults match faster-whisper's
    defaults so existing callers that only pass `language=` still work.

    V2.3 (CrisperWhisper-Integration-UI): a `crisperwhisper_mode` field was added
    for the verbatim/intended transcription mode. It has a default so existing
    callers (and the faster-whisper engine) are unaffected — the field is only
    read by the CrisperWhisper engine via getattr(options, "crisperwhisper_mode",
    None).

    Notes:
      - `word_timestamps` defaults to True (faster-whisper default). M2 word-level
        speaker assignment REQUIRES word timestamps — do not set False in batch mode.
      - `temperature` is a comma-separated fallback ladder (string), parsed to a
        tuple of floats inside the engine. Empty string → faster-whisper default.
      - `chunk_length_s` and `batch_size` are accepted but NOT passed to
        `WhisperModel.transcribe()` (faster-whisper handles internal chunking).
        They are kept here for future use (e.g. batched inference pipeline).
      - MOSS-specific options (moss_*) were removed in V2.1 when the MOSS engine
        was deleted. Only the faster-whisper chain remains (plus CrisperWhisper
        as an opt-in alternative).
    """
    language: str = "auto"
    hotwords: str = ""
    # Filled by the pipeline: where speech was found, in seconds (None: unknown),
    # and a callback for the percentage that is done.
    speech_regions: Optional[list] = None
    on_progress: Optional[Callable[[float], None]] = None
    # Advanced transcription options (M2 — wired from UI → engine)
    task: str = "transcribe"          # "transcribe" or "translate"
    beam_size: int = 1                # 1=greedy (fast), 5=balanced, 10=quality
    temperature: str = "0.0,0.2,0.4,0.6,0.8,1.0"  # comma-separated fallback ladder
    chunk_length_s: int = 30          # Whisper receptive field is 30s (reserved)
    batch_size: int = 1               # parallel chunks (reserved, 1=safest)
    word_timestamps: bool = True      # faster-whisper default (needed for M2)
    # Off, Whisper Turbo skips whole sentences in long recordings.
    condition_on_prev_tokens: bool = True
    compression_ratio_threshold: float = 2.4
    no_speech_threshold: float = 0.6
    logprob_threshold: float = -1.0
    # Whisper's hard limit is 448 TOTAL tokens (prompt + generated). The prompt
    # (special tokens + optional hotwords + condition_on_previous_tokens context)
    # typically consumes 30–150 tokens. A default of 224 leaves 224 for the
    # prompt, which is safe in virtually all cases. The engine also has a
    # retry-without-max_new_tokens fallback if this value still exceeds the limit.
    max_new_tokens: int = 224

    # ── CrisperWhisper-specific (V2.3 — CrisperWhisper-Integration-UI) ──
    # Used only when engine_id == "crisper_whisper". The CrisperWhisper engine
    # reads this via `getattr(options, "crisperwhisper_mode", None)` so existing
    # callers that don't set it get the engine's default mode (verbatim).
    #   "verbatim" — preserve exactly what was spoken (fillers, stutters, vocal
    #                events like [UM], [LAUGHTER])
    #   "intended" — clean, readable transcript (numbers/dates formatted,
    #                disfluencies removed)
    crisperwhisper_mode: str = "verbatim"

    # V2.4 (Issue 4 — Fix-CW-Speakers-UI-Quality): CrisperWhisper model size.
    # One of "large", "turbo", "medium", "small". The UI shows a "Model size"
    # dropdown when CrisperWhisper is selected; the PipelineWorker reads this
    # value from advanced_options and forwards it to EnginePool.get_asr(), which
    # calls CrisperWhisperAsrEngine.set_model_size() on the freshly-constructed
    # engine BEFORE load(). The CrisperWhisper engine itself does NOT read this
    # field at transcribe() time (model size is a load-time concern, not a
    # per-transcription option). The field is kept on AsrOptions for API
    # symmetry with crisperwhisper_mode and to allow non-UI callers (e.g. a
    # future CLI) to set it.
    #   "large"  — best quality (default; matches the original hardcoded MODEL_ID)
    #   "turbo"  — fastest, slight quality drop
    #   "medium" — good tradeoff
    #   "small"  — smallest, fastest
    crisperwhisper_model_size: str = "large"


# ─── Progress reporting ───────────────────────────────────────────────

@dataclass
class PipelineProgress:
    """Progress update from the pipeline. Stage-based, not model-based."""
    stage: str          # "Loading Audio", "Voice Activity Detection", etc.
    percent: float      # 0.0–100.0
    message: str = ""   # Optional detail message


# ─── Cancellation ─────────────────────────────────────────────────────

@dataclass
class CancelToken:
    """Thread-safe cancellation token for long-running operations."""
    _cancelled: bool = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled


# ─── Engine capabilities ─────────────────────────────────────────────

@dataclass
class EngineCapabilities:
    """Describes what an ASR engine can do.

    The UI reacts to these flags, NOT to engine names. Each engine declares its
    capabilities at registration time. The UI shows/hides options based on these.

    Added in V2.2 (ModularASR-Registry-Capabilities) to support a pluggable
    ASR engine registry. The legacy flat booleans on EngineInfo
    (supports_batch / supports_streaming / supports_hungarian) are kept for
    backwards-compat — existing code that reads them continues to work — but
    new code SHOULD read these capability flags instead.
    """
    # Core transcription
    supports_word_timestamps: bool = False      # word-level start/end times
    supports_confidence: bool = False           # per-segment/per-word confidence scores
    supports_language_detection: bool = False   # auto-detect spoken language
    supports_vad: bool = False                  # built-in voice activity detection (engine-level)

    # Transcription modes
    supports_verbatim: bool = False             # preserve disfluencies (fillers, stutters, false starts)
    supports_intended: bool = False             # clean, formatted output (numbers, dates expanded)
    supports_translate: bool = False            # translate speech to English text

    # Input features
    supports_hotwords: bool = False             # bias recognition toward specific terms
    supports_initial_prompt: bool = False       # pass context text to the decoder

    # Execution
    supports_live: bool = True                  # can be used in Live mode (incremental chunks)
    supports_streaming: bool = False            # true streaming with partial results
    supports_longform: bool = False             # seamless audio >30s (no chunk-boundary artifacts)

    # Quality / robustness
    supports_hallucination_mitigation: bool = False  # built-in loop detection / repair


# ─── Engine info ──────────────────────────────────────────────────────

@dataclass
class EngineInfo:
    """Metadata about an engine instance. For UI display and diagnostics only.

    The flat boolean fields (supports_batch / supports_streaming /
    supports_hungarian) are kept for backwards-compat with code that was
    written before V2.2. New code SHOULD read the structured `capabilities`
    field instead — it is the canonical source of feature flags going forward
    and covers a much richer set of capabilities (word timestamps, hotwords,
    hallucination mitigation, etc.).
    """
    name: str                       # "Whisper Turbo", "Silero VAD", etc.
    version: str = ""               # "1.0", "3.1", etc.
    device: str = "cuda"            # "cuda", "cpu"
    supports_batch: bool = True       # keep for backwards-compat
    supports_streaming: bool = False   # keep for backwards-compat
    supports_hungarian: bool = False   # keep for backwards-compat
    capabilities: EngineCapabilities = field(default_factory=EngineCapabilities)

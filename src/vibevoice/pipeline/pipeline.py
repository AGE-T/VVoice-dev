"""
VibeVoice Studio — Pipeline Orchestrator

Simple sequential coordinator. The ONLY component that coordinates
execution order. No engine ever calls another engine.

v1.0: Sequential batch processing on a single background thread.
v2.0: Queue-based streaming (only for slow stages: ASR + Speaker).

M1+M3 changes:
- Returns Conversation (with ConversationMetadata) instead of flat Transcript.
- Alignment stage REMOVED (faster-whisper provides word_timestamps natively).
- Consistency checks emitted to logs only (NOT stored in the model).

Features:
- Stage-based progress reporting (not model-based)
- Cancellation support via CancelToken
- Performance logging per stage (stage_timings in ConversationMetadata)
- Clean cancellation: stops between stages, frees resources
"""
from __future__ import annotations

import logging
import time
from typing import Optional, Callable
import numpy as np

from .types import (
    Conversation, ConversationMetadata, AsrOptions,
    CancelToken, PipelineProgress,
)
from .engines import VadEngine, AsrEngine, AlignmentEngine, SpeakerEngine

logger = logging.getLogger(__name__)

# Progress callback type: (PipelineProgress) -> None
ProgressCallback = Callable[[PipelineProgress], None]

# Stage names (model-agnostic, for UI display)
STAGE_LOADING_AUDIO = "Loading Audio"
STAGE_PREPROCESSING = "Preprocessing"
STAGE_VAD = "Voice Activity Detection"
STAGE_ASR = "Speech Recognition"
# M3: Alignment stage removed — faster-whisper provides word_timestamps natively.
# We keep the constant for backwards-compat references in logs/UI mappings,
# but the pipeline no longer executes an alignment stage.
STAGE_ALIGNMENT = "Alignment"
STAGE_SPEAKER = "Speaker Diarization"
STAGE_BUILDING = "Building Transcript"
STAGE_DONE = "Done"


class Pipeline:
    """Sequential pipeline orchestrator.

    Coordinates: Preprocess → VAD → ASR → Speaker → Build
    Each stage is an independent engine with a common interface.
    No engine ever calls another engine — only the orchestrator does.

    Note: the alignment stage is no longer executed. faster-whisper provides
    word-level timestamps natively (word_timestamps=True), making a separate
    wav2vec2 alignment pass redundant and slow. The AlignmentEngine is still
    accepted in __init__ for backwards-compat (it may be a PassthroughEngine),
    but it is never invoked.
    """

    def __init__(
        self,
        vad: VadEngine,
        asr: AsrEngine,
        alignment: AlignmentEngine,
        speaker: SpeakerEngine,
    ):
        self.vad = vad
        self.asr = asr
        self.alignment = alignment
        self.speaker = speaker

    def process_file(
        self,
        audio: np.ndarray,
        sample_rate: int,
        options: AsrOptions,
        source_file: str = "",
        on_progress: Optional[ProgressCallback] = None,
        cancel: Optional[CancelToken] = None,
    ) -> Conversation:
        """Process a complete audio file through the full pipeline.

        Args:
            audio: (N,) float32 mono audio, 16kHz
            sample_rate: typically 16000
            options: AsrOptions (language, hotwords, etc.)
            source_file: original filename for metadata
            on_progress: callback for UI updates
            cancel: cancellation token (check between stages)

        Returns:
            Conversation with segments, full_text, and metadata
            (including stage_timings). Diagnostics are emitted to logs only.
        """
        start_time = time.time()
        stage_timings: dict = {}

        def progress(stage: str, pct: float = 0.0, msg: str = ""):
            if on_progress:
                on_progress(PipelineProgress(stage=stage, percent=pct, message=msg))

        def check_cancel():
            if cancel and cancel.is_cancelled:
                raise RuntimeError("Pipeline cancelled by user")

        def time_stage(name: str, fn: Callable, *args, **kwargs):
            """Execute a stage, measure time, and store in stage_timings."""
            stage_start = time.time()
            result = fn(*args, **kwargs)
            elapsed = time.time() - stage_start
            stage_timings[name] = round(elapsed, 2)
            return result

        audio_duration = len(audio) / sample_rate

        try:
            # ─── Stage 1: VAD ────────────────────────────────────────
            check_cancel()
            progress(STAGE_VAD, 0.0)
            speech_segments = time_stage(STAGE_VAD, self.vad.detect, audio, sample_rate, cancel)
            progress(STAGE_VAD, 100.0, f"{len(speech_segments)} segments")

            if not speech_segments:
                metadata = ConversationMetadata(
                    source_file=source_file,
                    duration_seconds=audio_duration,
                    processing_seconds=round(time.time() - start_time, 2),
                    engine_name=self.asr.info.name,
                    language=None,
                    stage_timings=stage_timings,
                )
                return Conversation(
                    full_text="(no speech detected)",
                    metadata=metadata,
                )

            # ─── Stage 2: ASR ────────────────────────────────────────
            check_cancel()
            progress(STAGE_ASR, 0.0)
            options.speech_regions = speech_segments
            options.on_progress = lambda percent: progress(STAGE_ASR, percent)
            segments = time_stage(STAGE_ASR, self.asr.transcribe, audio, sample_rate, options, cancel)
            progress(STAGE_ASR, 100.0, f"{len(segments)} text segments")

            if not segments:
                metadata = ConversationMetadata(
                    source_file=source_file,
                    duration_seconds=audio_duration,
                    processing_seconds=round(time.time() - start_time, 2),
                    engine_name=self.asr.info.name,
                    language=None,
                    stage_timings=stage_timings,
                )
                return Conversation(
                    full_text="(no transcription produced)",
                    metadata=metadata,
                )

            # M3: Alignment stage REMOVED.
            # faster-whisper returns word-level timestamps directly via
            # word_timestamps=True. A separate wav2vec2 alignment pass would
            # be redundant and adds ~3s of latency per file.

            # ─── Stage 3: Speaker Diarization (enriches IN-PLACE) ────
            check_cancel()
            progress(STAGE_SPEAKER, 0.0)
            time_stage(STAGE_SPEAKER, self.speaker.diarize, segments, audio, sample_rate, cancel)
            progress(STAGE_SPEAKER, 100.0)

            # ─── Stage 4: Build conversation ─────────────────────────
            check_cancel()
            progress(STAGE_BUILDING, 0.0)
            full_text = " ".join(s.text for s in segments if s.text).strip()
            stage_timings[STAGE_BUILDING] = round(
                time.time() - start_time - sum(stage_timings.values()), 2
            )

            # Detect language from the first segment that has one (ASR fills it).
            detected_language = None
            for s in segments:
                if s.language:
                    detected_language = s.language
                    break
            # Honor explicit user choice over auto-detect.
            if options.language and options.language != "auto":
                detected_language = options.language

            metadata = ConversationMetadata(
                source_file=source_file,
                duration_seconds=audio_duration,
                processing_seconds=round(time.time() - start_time, 2),
                engine_name=self.asr.info.name,
                language=detected_language,
                stage_timings=stage_timings,
            )

            conversation = Conversation(
                segments=segments,
                full_text=full_text,
                metadata=metadata,
            )

            # Consistency checks — log only, do NOT store in the model.
            try:
                self._log_consistency_issues(conversation, audio_duration)
            except Exception:
                # Diagnostics must never break the pipeline.
                logger.exception("Consistency check raised (ignored)")

            progress(STAGE_DONE, 100.0)
            return conversation

        except RuntimeError as e:
            if "cancelled" in str(e).lower():
                # Clean up: unload models to free GPU memory
                progress("Cancelled", 0.0, "Cleaning up…")
                raise
            raise
        except Exception:
            raise

    def _log_consistency_issues(
        self, conversation: Conversation, audio_duration: float
    ) -> None:
        """Emit diagnostic warnings for malformed segments.

        These checks are LOG-ONLY — they do NOT modify the Conversation and
        are NOT stored in metadata. The pipeline always returns the best
        output it can; diagnostics help developers spot engine regressions.
        """
        if not conversation.segments:
            return

        issues: list[str] = []

        for i, seg in enumerate(conversation.segments):
            # end < start (or equal) — usually a missing-timestamp bug.
            if seg.end < seg.start:
                issues.append(
                    f"seg[{i}] end<start: start={seg.start:.3f} end={seg.end:.3f}"
                )
            # end == 0.0 — ASR didn't fill it in.
            if seg.end == 0.0:
                issues.append(f"seg[{i}] end=0.0 (missing timestamp)")
            # Negative duration.
            duration = seg.end - seg.start
            if duration < 0:
                issues.append(f"seg[{i}] negative duration: {duration:.3f}s")
            # Suspiciously long segment (>5x the audio duration is almost
            # certainly a hallucination or a timestamp wraparound).
            if audio_duration > 0 and duration > audio_duration * 5:
                issues.append(
                    f"seg[{i}] duration {duration:.3f}s >> audio {audio_duration:.3f}s"
                )

        # Missing speaker labels — only a problem if the user expected them
        # (i.e. some segments have speakers but others don't).
        speakers_present = sum(1 for s in conversation.segments if s.speaker)
        if 0 < speakers_present < len(conversation.segments):
            issues.append(
                f"mixed speaker labels: {speakers_present}/{len(conversation.segments)} segments have speakers"
            )

        if issues:
            logger.warning(
                "Consistency issues in Conversation(source=%r, segments=%d):",
                conversation.metadata.source_file,
                len(conversation.segments),
            )
            for line in issues:
                logger.warning("  - %s", line)

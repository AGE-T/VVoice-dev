"""Runs the pipeline on a worker thread and reports to the page with signals.
"""
from __future__ import annotations

import logging
import os
from typing import Optional
from PySide6.QtCore import QThread, Signal

from ...pipeline.types import AsrOptions, CancelToken, PipelineProgress
from ...pipeline.pipeline import Pipeline
from ...pipeline.preprocessor import AudioPreprocessor
from ...pipeline.engine_pool import engine_pool

logger = logging.getLogger(__name__)


# Human-readable mode name for status messages. There is exactly one
# user-facing mode after RemoveMOSS-Complete (V2.1) — the legacy
# "whisper_only" and "moss_e2e" keys are kept here ONLY so any code path
# that still passes them (e.g. a restored settings value) gets a sensible
# display name; EnginePool normalizes them all to Faster-Whisper.
MODE_NAMES = {
    "whisper_diarization": "Canary + Diarization",
}

VALID_MODES = {"whisper_diarization"}


class PipelineWorker(QThread):
    """Runs the pipeline on a background thread.

    Signals:
        progress(str, float) - (stage_name, percent)
        status(str)          - detailed status message
        engine_status(dict)  - which engines loaded, which fell back
        file_done(str, str, list, dict) - (filename, text, segments, stats)
        file_error(str, str) - (filename, error)
        finished_all()
    """
    progress = Signal(str, float)
    status = Signal(str)
    engine_status = Signal(dict)
    file_done = Signal(str, str, list, dict)
    file_error = Signal(str, str)
    finished_all = Signal()

    def __init__(
        self,
        files: list[str],
        language: str = "auto",
        mode: str = "whisper_diarization",
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        advanced_options: Optional[dict] = None,
    ):
        super().__init__()
        self._files = files
        self._language = language
        self._min_speakers = min_speakers
        self._max_speakers = max_speakers
        # Advanced ASR options (M2). Dict of overrides passed through to
        # AsrOptions. None → use AsrOptions defaults (backwards-compatible
        # with callers that only set the language).
        self._advanced_options = advanced_options
        if mode not in VALID_MODES:
            mode = "whisper_diarization"
        self._mode = mode
        self._cancelled = False
        self._cancel_token = CancelToken()
        self._pipeline: Optional[Pipeline] = None

    @property
    def mode(self) -> str:
        return self._mode

    def cancel(self):
        self._cancelled = True
        self._cancel_token.cancel()

    # ------------------------------------------------------------------ run
    def run(self):
        try:
            mode_name = MODE_NAMES.get(self._mode, self._mode)
            # Show whether engines are already cached (fast) or need loading
            cached_count = sum(
                1 for et in ("vad", "asr", "alignment", "speaker")
                if engine_pool.is_cached(self._mode, et)
            )
            if cached_count > 0:
                self.status.emit(
                    f"Mode: {mode_name} - {cached_count}/4 engines cached, "
                    f"loading missing engines..."
                )
            else:
                self.status.emit(f"Mode: {mode_name} - loading engines...")

            engine_status: dict = {}

            # ─── Load engines via the pool (cached after first run) ──────
            vad, vad_impl = engine_pool.get_vad(self._mode, self._emit_status)
            engine_status["vad"] = vad_impl

            asr, asr_impl = engine_pool.get_asr(
                self._mode, self._emit_status,
            )
            engine_status["asr"] = asr_impl

            alignment, align_impl = engine_pool.get_alignment(self._mode, self._emit_status)
            engine_status["alignment"] = align_impl

            speaker, speaker_impl = engine_pool.get_speaker(self._mode, self._emit_status)
            engine_status["speaker"] = speaker_impl

            # Apply user-specified speaker bounds to the Pyannote engine.
            # This helps when auto-detect misses speakers (e.g. 3 detected as 2).
            # The engine instance is cached by EnginePool, so we set bounds
            # before each run - they persist until changed.
            # Always set, so that bounds from an earlier run do not linger.
            if speaker_impl == "pyannote":
                speaker._min_speakers = self._min_speakers
                speaker._max_speakers = self._max_speakers

            # If the speaker engine fell back, include the real error + traceback
            # so the UI dialog can show the actual cause.
            if speaker_impl == "pass-through" and self._mode == "whisper_diarization":
                fb_err = engine_pool.get_fallback_error(self._mode, "speaker")
                if fb_err:
                    error_detail, tb = fb_err
                    logger.error("[Pyannote] Load failed: %s", error_detail)
                    logger.error("[Pyannote] Traceback:\n%s", tb)
                    engine_status["speaker_error"] = error_detail
                    engine_status["speaker_traceback"] = tb
                    self.status.emit(
                        f"WARNING: Pyannote failed: {error_detail[:200]}"
                    )

            # If the alignment engine fell back, include the error too
            if align_impl == "pass-through" and self._mode == "whisper_diarization":
                fb_err = engine_pool.get_fallback_error(self._mode, "alignment")
                if fb_err:
                    error_detail, tb = fb_err
                    logger.error("[alignment] Load failed: %s", error_detail)
                    logger.error("[alignment] Traceback:\n%s", tb)
                    engine_status["alignment_error"] = error_detail

            # Emit the engine status to the UI
            self.engine_status.emit(engine_status)

            self._pipeline = Pipeline(vad, asr, alignment, speaker)

            for filepath in self._files:
                if self._cancelled:
                    break

                filename = os.path.basename(filepath)
                # Emit a status so the UI can mark the file row as "working"
                self.status.emit(f"Starting: {filename}")

                try:
                    # Load + preprocess audio
                    self.status.emit(f"Loading audio: {filename}")
                    self.progress.emit("Loading Audio", 0.0)

                    audio, sr = AudioPreprocessor.load_file(filepath)
                    options = AsrOptions(
                        language=self._language,
                        task=(self._advanced_options or {}).get("task", "transcribe"),
                    )

                    # Run pipeline
                    transcript = self._pipeline.process_file(
                        audio=audio,
                        sample_rate=sr,
                        options=options,
                        source_file=filename,
                        on_progress=self._on_progress,
                        cancel=self._cancel_token,
                    )

                    # Convert to UI format — preserve ALL fields so the
                    # export engine can reconstruct TranscriptSegment objects
                    # with words, language, and confidence (not just the 4
                    # columns shown in the QTableWidget).
                    seg_list = []
                    for seg in transcript.segments:
                        seg_list.append({
                            "start": seg.start,
                            "end": seg.end,
                            "text": seg.text,
                            "speaker": seg.speaker,
                            "words": seg.words,
                            "language": seg.language,
                            "confidence": seg.confidence,
                        })

                    # Read stats from conversation.metadata (M1: metadata is
                    # now a sub-object, not flat fields on the Conversation).
                    meta = transcript.metadata
                    stats = {
                        "filename": filename,
                        "file_path": filepath,
                        "model_name": meta.engine_name,
                        "engine": meta.engine_name,
                        "mode": self._mode,
                        "task": options.task,
                        "language": meta.language or "auto",
                        "chars": transcript.char_count,
                        "words": transcript.word_count,
                        "segments": transcript.segment_count,
                        "duration_seconds": meta.duration_seconds,
                        "processing_seconds": meta.processing_seconds,
                        "rtf": (meta.processing_seconds / meta.duration_seconds
                                if meta.duration_seconds > 0 else 0),
                        "stage_timings": meta.stage_timings,
                    }

                    self.file_done.emit(filename, transcript.full_text, seg_list, stats)
                    self.status.emit(
                        f"Done: {filename} ({transcript.char_count} chars, "
                        f"{transcript.processing_seconds:.1f}s)"
                    )

                except Exception as e:
                    if self._cancelled:
                        self.file_error.emit(filename, "cancelled")
                        break
                    logger.exception("Pipeline file error: %s", filename)
                    self.file_error.emit(filename, str(e))

            self.finished_all.emit()

        except Exception as e:
            logger.exception("Pipeline run failed")
            self.file_error.emit("pipeline", str(e))
            self.finished_all.emit()
        finally:
            # NOTE: We do NOT unload engines here. The EnginePool caches them
            # for reuse on the next pipeline run. This saves 3-5 seconds of
            # model loading on every run after the first.
            #
            # Engines are only unloaded when:
            # 1. The user clicks "Clear Cache" in Downloads page
            # 2. The app exits
            # 3. A cached engine fails is_ready() check (auto-reload on next run)
            self._pipeline = None

    def _emit_status(self, message: str) -> None:
        """Status callback for the EnginePool - forwards to the UI."""
        self.status.emit(message)

    def _on_progress(self, p: PipelineProgress):
        self.progress.emit(p.stage, p.percent)
        if p.message:
            self.status.emit(f"{p.stage}: {p.message}")
        else:
            self.status.emit(p.stage)

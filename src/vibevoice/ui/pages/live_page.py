"""
VibeVoice Studio — Live Transcription Page

Real-time microphone transcription using the pipeline architecture.
Captures audio from the microphone, chunks it, and runs the full pipeline
(Silero VAD + Canary + Pyannote)
on each chunk for near-real-time transcription with diarization.

A pause in the speech ends a chunk, so the text comes in sentence-like pieces.
"""
from __future__ import annotations

import logging
import time
import numpy as np
from typing import Optional

from PySide6.QtCore import Qt, QThread, Signal, QTimer, Slot
from PySide6.QtWidgets import (
    QComboBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QWidget,
)

from .base_page import BasePage
from .transcription_page import fill_languages
from ..widgets.transcript_panel import TranscriptPanel
from ... import transcript as tr
from ...downloaders import speech_model
from ...audio import WaveformModel, WaveformWidget

logger = logging.getLogger(__name__)

# Audio sample rate (Hz) — fixed at 16 kHz for the model.
SAMPLE_RATE = 16000

# VAD frame size for pause-based chunking: 32ms = 512 samples at 16kHz.
# This is the granularity at which RMS energy is computed and the
# speaking/silence state machine advances.
VAD_FRAME_SAMPLES = 512


class LiveCaptureWorker(QThread):
    """Captures audio from the microphone and emits chunks for transcription.

    Two chunking strategies:

    - ``"pause"`` (default): RMS-energy voice activity detection. Audio is
      accumulated continuously; when a sustained silence (pause) is detected
      after speech, the accumulated audio is emitted as a single
      sentence-like chunk. A hard ``max_chunk_duration_s`` cap prevents
      unbounded buffering for long uninterrupted speech.
    - ``"fixed"``: legacy behavior — emit every ``fixed_chunk_duration_s``
      seconds regardless of speech/silence.

    If ``auto_pause_on_silence`` is True, the worker emits ``auto_paused``
    when sustained silence exceeds 3 seconds (after speech has been seen),
    so the page can pause recording automatically.
    """

    chunk_ready = Signal(np.ndarray, float)  # audio chunk, start time in the recording
    status_update = Signal(str)            # status message
    error = Signal(str)                    # error message
    auto_paused = Signal()                 # auto-pause triggered (sustained silence)
    auto_resumed = Signal()                # auto-resume detected speech after auto-pause

    # VAD frame size: 32ms at 16kHz = 512 samples.
    _VAD_FRAME_SAMPLES = VAD_FRAME_SAMPLES
    # Auto-pause silence threshold (ms). Sustained silence beyond this
    # triggers auto_paused (when the feature is enabled).
    _AUTO_PAUSE_SILENCE_MS = 3000

    def __init__(
        self,
        language: str = "auto",
        chunking_strategy: str = "pause",
        silence_threshold: float = 0.02,
        pause_duration_ms: int = 700,
        min_chunk_duration_s: float = 0.5,
        max_chunk_duration_s: float = 30.0,
        fixed_chunk_duration_s: float = 10.0,
        auto_pause_on_silence: bool = False,
        waveform_model: Optional[WaveformModel] = None,
        wav_output_path: Optional[str] = None,
        device: Optional[int] = None,
    ):
        super().__init__()
        self._device = device  # None: the one set in Windows
        self._language = language
        self._chunking_strategy = (
            chunking_strategy if chunking_strategy in ("pause", "fixed") else "pause"
        )
        self._silence_threshold = float(silence_threshold)
        self._pause_duration_ms = int(pause_duration_ms)
        self._min_chunk_duration_s = float(min_chunk_duration_s)
        self._max_chunk_duration_s = float(max_chunk_duration_s)
        self._fixed_chunk_duration_s = float(fixed_chunk_duration_s)
        self._auto_pause_on_silence = bool(auto_pause_on_silence)
        self._running = False
        self._paused = False
        self._auto_paused = False
        # Listening mode flag — set when auto-pause fires. While True, the
        # capture worker continues to receive audio (so it can detect speech
        # and auto-resume) but does NOT buffer/emit chunks. This replaces
        # the old behavior of fully pausing the worker (which made auto-
        # resume impossible because no audio was being processed).
        self._auto_paused_listening = False
        # Reset flag — set by audio_callback when exiting listening mode
        # (auto-resume or manual resume). _process_frames checks this at
        # the start of its next call and resets silence_frames + speaking
        # state. Without this, the auto-pause check would immediately re-
        # fire because silence_frames is still high from before auto-pause.
        self._reset_silence_state = False
        # WAV output path — if set, the PCM stream is written to this file
        # simultaneously with the chunk buffer + waveform model. This is the
        # canonical recording, used for playback after Stop & Save.
        self._wav_output_path = wav_output_path
        self._wav_writer = None  # soundfile writer, opened in run()
        # Waveform model — fed the SAME PCM stream as the chunk buffer (no
        # double decode). The model extracts RMS amplitude peaks for the
        # waveform widget's live display. Thread-safe: append_samples() is
        # called from this capture thread; the widget reads from the UI thread.
        self._waveform_model = waveform_model

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False
        self._auto_paused = False  # allow auto-pause to fire again after manual resume
        self._auto_paused_listening = False  # exit listening mode if active
        # Queue a silence-state reset on the next _process_frames call so
        # the auto-pause check doesn't immediately re-fire (silence_frames
        # is still high from before the pause).
        self._reset_silence_state = True

    @property
    def is_paused(self):
        return self._paused

    @property
    def is_auto_paused(self):
        return self._auto_paused

    def stop(self):
        self._running = False

    def run(self):
        try:
            import sounddevice as sd
        except ImportError:
            self.error.emit("sounddevice not installed. Run: pip install sounddevice")
            return

        self._running = True

        # Announce the active chunking strategy so the UI can show it.
        if self._chunking_strategy == "fixed":
            self.status_update.emit(
                f"🎤 Microphone capture started — fixed {self._fixed_chunk_duration_s:.1f}s chunks…"
            )
        else:
            self.status_update.emit(
                "🎤 Microphone capture started — pause-based chunking "
                f"(silence≤{self._silence_threshold:.3f}, pause≥{self._pause_duration_ms}ms, "
                f"min={self._min_chunk_duration_s:.1f}s, max={self._max_chunk_duration_s:.0f}s)…"
            )
        logger.info(
            "LiveCaptureWorker strategy=%s threshold=%.4f pause_ms=%d "
            "min=%.2fs max=%.1fs fixed=%.1fs auto_pause=%s",
            self._chunking_strategy, self._silence_threshold,
            self._pause_duration_ms, self._min_chunk_duration_s,
            self._max_chunk_duration_s, self._fixed_chunk_duration_s,
            self._auto_pause_on_silence,
        )

        # ---- Rolling audio buffer ----
        # A list of 1-D float32 arrays; concatenated on emit.
        buffer: list[np.ndarray] = []
        total_buffered_samples = 0
        # Samples written to the recording so far, including silence that is
        # never transcribed. Chunk times are taken from this, so they match
        # the WAV file and the waveform.
        recorded_samples = 0

        # ---- WAV file writer (canonical recording) ----
        # Open the WAV file for streaming write. The PCM stream is written
        # here simultaneously with the chunk buffer + waveform model — no
        # double decode. This is the canonical recording, used for playback
        # after Stop & Save.
        if self._wav_output_path:
            try:
                import soundfile as sf
                self._wav_writer = sf.SoundFile(
                    self._wav_output_path,
                    mode='w',
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    subtype='FLOAT',
                )
                logger.info("LiveCapture: WAV recording to %s", self._wav_output_path)
            except Exception as e:
                logger.warning("LiveCapture: could not open WAV writer: %s", e)
                self._wav_writer = None

        # ---- Pause-detection state ----
        speaking = False                       # currently in a speech region
        silence_frames = 0                     # consecutive silent 32ms frames
        has_speech_ever = False                # any speech seen since capture start
        noise_floor: Optional[float] = None    # running-minimum RMS (informational)
        # Number of samples in the current buffer that were classified as
        # speech (NOT silence). Used for the min_chunk_duration gate so a
        # tiny noise blip followed by a long pause doesn't get emitted just
        # because the trailing silence inflated total_buffered_samples.
        speech_samples = 0

        # ---- Pre-computed constants (depend on user settings) ----
        frame_samples = self._VAD_FRAME_SAMPLES  # 512 @ 16kHz = 32ms
        pause_frame_target = max(
            1,
            int(round(
                (self._pause_duration_ms / 1000.0) * SAMPLE_RATE / frame_samples
            )),
        )
        # Auto-pause target is always >= pause target + 1 so chunk emit
        # fires first (we don't want to auto-pause with un-emitted audio).
        auto_pause_frame_target = max(
            pause_frame_target + 1,
            int(round(
                (self._AUTO_PAUSE_SILENCE_MS / 1000.0) * SAMPLE_RATE / frame_samples
            )),
        )
        min_chunk_samples = max(1, int(self._min_chunk_duration_s * SAMPLE_RATE))
        max_chunk_samples = max(
            min_chunk_samples + 1,
            int(self._max_chunk_duration_s * SAMPLE_RATE),
        )
        fixed_chunk_samples = max(1, int(self._fixed_chunk_duration_s * SAMPLE_RATE))

        # Tail of audio that didn't fill a full 32ms VAD frame (carried to
        # the next callback so we don't lose samples at frame boundaries).
        pending = np.empty(0, dtype=np.float32)

        def _emit_chunk(reason: str) -> None:
            """Concatenate the rolling buffer and emit it as a single chunk."""
            nonlocal buffer, total_buffered_samples, speaking, speech_samples
            if not buffer or total_buffered_samples == 0:
                return
            chunk = np.concatenate(buffer, axis=0).reshape(-1)
            start_s = (recorded_samples - total_buffered_samples) / SAMPLE_RATE
            duration_s = chunk.size / SAMPLE_RATE
            nf = noise_floor if noise_floor is not None else 0.0
            # INFO-level log (not debug) so the user can see chunk emit events
            # in the app log and diagnose chunking behavior. Shows duration,
            # reason, and speech ratio.
            speech_ratio = (speech_samples / chunk.size) if chunk.size > 0 else 0.0
            logger.info(
                "LiveCapture emit chunk: %.2fs (%s) — noise_floor=%.4f "
                "speech_ratio=%.1f%% buffered=%d",
                duration_s, reason, nf, speech_ratio * 100, chunk.size,
            )
            if chunk.size > 0:
                self.chunk_ready.emit(chunk, start_s)
            buffer = []
            total_buffered_samples = 0
            speech_samples = 0
            speaking = False  # reset speech state; silence_frames keeps climbing

        def _discard_buffer(reason: str) -> None:
            """Drop the accumulated buffer without emitting (e.g. too short)."""
            nonlocal buffer, total_buffered_samples, speaking, speech_samples
            if total_buffered_samples > 0:
                logger.debug(
                    "LiveCapture discard %d samples (%s, speech=%d)",
                    total_buffered_samples, reason, speech_samples,
                )
            buffer = []
            total_buffered_samples = 0
            speech_samples = 0
            speaking = False

        def _process_frames(samples: np.ndarray, emit_on_pause: bool = True) -> None:
            """Run RMS-based VAD over `samples` (1-D float32) in 32ms frames.

            Updates ``speaking``, ``silence_frames``, ``noise_floor``. Emits a
            chunk when a pause boundary is detected (if ``emit_on_pause``) or
            when the ``max_chunk_duration_s`` cap is hit. Triggers auto-pause
            when sustained silence exceeds 3s (after speech has been seen).

            In "fixed" mode, this is called with ``emit_on_pause=False`` so
            the VAD state is still tracked for auto-pause, but chunks are
            emitted by the fixed-interval logic in ``audio_callback``.
            """
            nonlocal speaking, silence_frames, has_speech_ever, noise_floor, pending, speech_samples
            if samples.size == 0:
                return

            # Reset silence state if requested (after auto-resume or manual
            # resume from listening mode). Without this, the auto-pause check
            # would immediately re-fire because silence_frames is still high
            # from before the pause (ping-pong between auto-pause and auto-
            # resume). The reset gives the user a fresh ~3s silence window.
            if self._reset_silence_state:
                silence_frames = 0
                speaking = False
                self._reset_silence_state = False

            # Prepend any leftover tail from the previous callback.
            if pending.size > 0:
                samples = np.concatenate([pending, samples])
                pending = np.empty(0, dtype=np.float32)

            n = samples.size
            full_frames = n // frame_samples
            if full_frames == 0:
                # Not enough samples for even one frame — stash for next call.
                pending = samples.copy()
                return

            consumed = full_frames * frame_samples
            frame_data = samples[:consumed].reshape(full_frames, frame_samples)
            if consumed < n:
                pending = samples[consumed:].copy()

            # RMS energy per frame. float32 is sufficient for [0,1] range
            # audio (sum of 512 squares is at most 512.0, no overflow).
            rms = np.sqrt(np.mean(frame_data ** 2, axis=1))

            # Update the noise floor (running minimum, informational only).
            # The actual speech/silence decision uses silence_threshold below.
            frame_min = float(np.min(rms)) if rms.size > 0 else 0.0
            if noise_floor is None:
                noise_floor = max(frame_min, 1e-6)
            else:
                noise_floor = max(min(noise_floor, frame_min), 1e-6)

            # ---- Per-frame state machine ----
            threshold = self._silence_threshold
            for e in rms:
                e = float(e)
                if e >= threshold:
                    speaking = True
                    has_speech_ever = True
                    silence_frames = 0
                    speech_samples += frame_samples
                else:
                    silence_frames += 1

                # Pause boundary: sustained silence after speech → emit chunk.
                # The min_chunk gate uses speech_samples (not total) so a tiny
                # noise blip followed by a long pause doesn't get emitted.
                if emit_on_pause and speaking and silence_frames >= pause_frame_target:
                    if speech_samples >= min_chunk_samples:
                        _emit_chunk("pause")
                    else:
                        # Too short — discard to avoid transcribing blips.
                        _discard_buffer("too-short")
                    # NOTE: silence_frames keeps climbing so auto-pause can
                    # still fire if the user stays silent after this chunk.
                    continue

                # Auto-pause on sustained silence (>3s after first speech).
                if (self._auto_pause_on_silence and not self._auto_paused
                        and has_speech_ever
                        and silence_frames >= auto_pause_frame_target):
                    # Flush any remaining speech in the buffer first (skip
                    # pure-silence tails to avoid a wasted model call).
                    if speech_samples > 0:
                        _emit_chunk("auto-pause-flush")
                    elif total_buffered_samples > 0:
                        _discard_buffer("auto-pause-silent")
                    self._auto_paused = True
                    # Enter listening mode — the capture worker continues to
                    # receive audio (so it can detect speech and auto-resume)
                    # but doesn't buffer/emit chunks. This replaces the old
                    # behavior of fully pausing the worker (which made auto-
                    # resume impossible because no audio was being processed).
                    self._auto_paused_listening = True
                    self.auto_paused.emit()
                    logger.info(
                        "LiveCapture auto-paused after %dms sustained silence "
                        "(listening for speech to auto-resume)",
                        self._AUTO_PAUSE_SILENCE_MS,
                    )
                    continue

                # Safety cap: max_chunk_duration hit even without a pause.
                if total_buffered_samples >= max_chunk_samples:
                    _emit_chunk("max-cap")
                    continue

        def audio_callback(indata, frames, time_info, status):
            if not self._running:
                raise sd.CallbackStop
            if self._paused:
                return
            nonlocal buffer, total_buffered_samples, recorded_samples
            # indata is (frames, 1) float32 — flatten to 1-D.
            samples = np.array(indata, dtype=np.float32).reshape(-1)
            recorded_samples += samples.size
            # Feed samples to the waveform model (same stream as the chunk
            # buffer — no double decode). The model extracts peak amplitudes
            # for the live waveform display. Always fed — even in listening
            # mode, so the user sees that audio is being received.
            if self._waveform_model is not None:
                self._waveform_model.append_samples(samples)
            # Write to the WAV file (canonical recording for playback).
            # Always written — even silence during auto-pause is part of the
            # session audio for Phase 2 Pyannote diarization.
            if self._wav_writer is not None:
                try:
                    self._wav_writer.write(samples)
                except Exception:
                    pass  # don't let WAV write errors crash the capture

            # Listening mode (auto-paused): compute RMS to detect speech,
            # but DON'T buffer or emit chunks. When speech is detected
            # (energy >= threshold), exit listening mode and emit
            # auto_resumed so the UI can update. This is the key fix that
            # enables auto-resume — previously the worker was fully paused
            # (via _paused=True) so no audio was processed and speech
            # couldn't be detected.
            if self._auto_paused_listening:
                if samples.size > 0:
                    rms = float(np.sqrt(np.mean(samples ** 2)))
                    if rms >= self._silence_threshold:
                        # Speech detected — exit listening mode + emit
                        # auto_resumed. Set _reset_silence_state so the
                        # next _process_frames call resets silence_frames
                        # (avoids immediate re-fire of auto-pause).
                        self._auto_paused_listening = False
                        self._auto_paused = False  # allow auto-pause to fire again
                        self._reset_silence_state = True
                        self.auto_resumed.emit()
                        logger.info(
                            "LiveCapture auto-resumed — speech detected "
                            "(rms=%.4f >= threshold=%.4f)",
                            rms, self._silence_threshold,
                        )
                return  # don't buffer/emit in listening mode

            buffer.append(samples.copy())
            total_buffered_samples += samples.size

            if self._chunking_strategy == "fixed":
                # Fixed-interval chunk emission (legacy behavior).
                if total_buffered_samples >= fixed_chunk_samples:
                    _emit_chunk("fixed")
                # Still run VAD for auto-pause tracking (no pause-boundary
                # emits — chunks come from the fixed-interval logic above).
                if self._auto_pause_on_silence and not self._auto_paused:
                    _process_frames(samples, emit_on_pause=False)
                return

            _process_frames(samples, emit_on_pause=True)

        try:
            with sd.InputStream(
                device=self._device,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype='float32',
                callback=audio_callback,
                blocksize=1024,
            ):
                while self._running:
                    sd.sleep(100)

        except Exception as e:
            self.error.emit(f"Microphone error: {e}")
        finally:
            # Close the WAV writer (flush + finalize the file)
            if self._wav_writer is not None:
                try:
                    self._wav_writer.close()
                    logger.info("LiveCapture: WAV recording closed: %s", self._wav_output_path)
                except Exception:
                    pass
                self._wav_writer = None
            # Flush any remaining buffered audio so we don't lose the tail.
            # Skip pure-silence tails (speech_samples == 0) to avoid wasting
            # a model call on trailing silence after the last pause boundary.
            if total_buffered_samples > 0 and speech_samples > 0:
                _emit_chunk("flush")
            elif total_buffered_samples > 0:
                _discard_buffer("flush-silent")
            self.status_update.emit("🎤 Microphone capture stopped.")


class LiveTranscribeWorker(QThread):
    """Transcribes audio chunks using the pipeline.

    Runs ASR + Speaker diarization on each chunk. Emits text_ready for simple
    text display, and segments_ready for structured output (with timestamps
    + speaker labels).
    """

    text_ready = Signal(str, float, float)  # (text, start_time, end_time)
    segments_ready = Signal(list, float, float)  # (segments, start_time, end_time)
    status_update = Signal(str)
    engine_status = Signal(dict)  # which engines loaded, which fell back
    model_ready = Signal()  # emitted when ASR model is loaded and ready
    error = Signal(str)
    load_failed = Signal(str)  # engines could not be loaded; nothing was recorded

    # ── Phase 2 (finalization) signals ─────────────────────────────────
    # Phase 1 = incremental ASR during recording (text_ready / segments_ready
    # with speaker=None). Phase 2 = Pyannote + M2 speaker attribution on the
    # FULL recording after Stop & Save. These signals let the UI show
    # "Running diarization…" and replace the provisional segments with the
    # final ones (speakers filled in).
    finalization_started = Signal()        # Phase 2 begins (UI shows "Running diarization...")
    segments_final = Signal(list)          # Final segments WITH speakers (replaces provisional)
    finalization_done = Signal()           # Phase 2 complete (UI can save to history)

    def __init__(self, language: str = "auto"):
        super().__init__()
        self._language = language
        self._queue = []
        self._running = False
        self._pipeline = None
        self._asr_engine = None

        # Session Accumulator: stores the full session audio + all provisional
        # segments for Phase 2 (finalization). The audio is accumulated
        # chunk-by-chunk as ASR processes them. The segments are the
        # TranscriptSegment objects (NOT dicts — we need the objects so
        # diarize() can modify them in-place).
        self._audio_buffer: list[tuple[float, np.ndarray]] = []  # (start time, chunk)
        self._all_segments: list = []  # list[TranscriptSegment] (provisional, speaker=None)
        self._finalizing: bool = False  # Phase 2 trigger
        self._speaker_impl: str = ""  # "pyannote" or "pass-through" (from engine_status)

    def add_chunk(self, audio: np.ndarray, start_time: float):
        """Queue a chunk; `start_time` is its position in the recording."""
        self._queue.append((start_time, audio))

    def stop(self):
        self._running = False

    def finalize(self) -> None:
        """Trigger Phase 2: run Pyannote + M2 on the full session audio.

        Called by LivePage._on_stop AFTER setting _running=False. The worker's
        main loop will finish processing any remaining chunks, then check
        _finalizing and run _run_finalization() before exiting.
        """
        self._finalizing = True

    def run(self):
        import logging
        import warnings
        from ...pipeline.types import AsrOptions, CancelToken
        from ...pipeline.pipeline import Pipeline
        from ...pipeline.engine_pool import engine_pool

        logger = logging.getLogger(__name__)
        self._running = True

        # Suppress noisy warnings that flood the console (which can cause
        # the run.bat console window to steal focus on Windows):
        # - torchcodec UserWarning (we use in-memory audio, not file decoding)
        # - transformers "pipelines sequentially" (we know, it's fine)
        warnings.filterwarnings("ignore", message=".*torchcodec.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*pipelines sequentially.*")
        warnings.filterwarnings("ignore", message=".*chunk_length_s.*")

        # Status callback that forwards to the UI
        def on_status(msg: str):
            self.status_update.emit(msg)

        # Initialize engines via the EnginePool (cached after first run).
        # This avoids reloading all 4 engines on every live session start,
        # which was flooding the console with model-loading logs and causing
        # the console window to steal focus from the Qt UI on Windows.
        engine_status = {}

        try:
            # Use "whisper_diarization" mode engines so we get real Pyannote
            # speaker diarization (not pass-through). This gives speaker labels
            # in live mode. Alignment is pass-through (too slow for real-time).
            vad, vad_impl = engine_pool.get_vad("whisper_diarization", on_status)
            engine_status["vad"] = vad_impl

            asr, asr_impl = engine_pool.get_asr(
                "whisper_diarization", on_status,
            )
            engine_status["asr"] = asr_impl

            alignment, align_impl = engine_pool.get_alignment("whisper_diarization", on_status)
            engine_status["alignment"] = align_impl

            # Speaker: real Pyannote (from whisper_diarization mode cache)
            speaker, speaker_impl = engine_pool.get_speaker("whisper_diarization", on_status)
            engine_status["speaker"] = speaker_impl
        except Exception as e:
            logger.exception("Live engine loading failed")
            self.load_failed.emit(f"Engine load failed: {e}")
            return

        # If speaker fell back, include the error for the UI dialog
        if speaker_impl == "pass-through":
            fb_err = engine_pool.get_fallback_error("whisper_diarization", "speaker")
            if fb_err:
                error_detail, tb = fb_err
                logger.error("[Pyannote] Live load failed: %s", error_detail)
                engine_status["speaker_error"] = error_detail
                engine_status["speaker_traceback"] = tb

        # Emit engine status to UI
        self.engine_status.emit(engine_status)

        self._asr_engine = asr
        self._pipeline = Pipeline(vad, asr, alignment, speaker)
        self._speaker_engine = speaker  # keep ref for per-chunk diarization
        self._speaker_impl = speaker_impl  # "pyannote" or "pass-through"
        self.status_update.emit("Speech model ready. Starting capture...")
        self.model_ready.emit()  # Signal the UI to start capture now

        cancel = CancelToken()
        options = AsrOptions(language=self._language)

        while self._running or self._queue:
            # Keep processing while running OR while there are chunks in the
            # queue (so Stop & Save doesn't lose the last in-flight chunk).
            if self._queue:
                start_time, chunk = self._queue.pop(0)
                chunk_duration = len(chunk) / SAMPLE_RATE
                # Kept even if the transcription of this chunk fails.
                self._audio_buffer.append((start_time, chunk))
                end_time = start_time + chunk_duration

                self.status_update.emit(f"Transcribing ({chunk_duration:.1f}s)...")

                try:
                    # Step 1: transcription
                    segments = self._pipeline.asr.transcribe(
                        chunk, SAMPLE_RATE, options, cancel
                    )

                    # Adjust segment AND word timestamps to be absolute
                    # (relative to the whole session, not just this chunk).
                    #
                    # BUG FIX (live_session.json analysis): previously only
                    # seg.start/seg.end were offset, but seg.words[*].start/end
                    # were left RELATIVE to the chunk. This produced inconsistent
                    # data where a segment started at 101.65s but its first word
                    # started at 14.48s. Now we offset word timestamps too.
                    for seg in segments:
                        seg.start += start_time
                        seg.end += start_time
                        # Offset each word's timestamps to absolute session time
                        if seg.words:
                            for w in seg.words:
                                if isinstance(w, dict):
                                    if "start" in w:
                                        w["start"] = float(w["start"]) + start_time
                                    if "end" in w:
                                        w["end"] = float(w["end"]) + start_time
                                else:
                                    # Word object (not dict) — set attributes
                                    if hasattr(w, "start") and w.start is not None:
                                        w.start = float(w.start) + start_time
                                    if hasattr(w, "end") and w.end is not None:
                                        w.end = float(w.end) + start_time

                    # Step 2: Speaker diarization (Pyannote)
                    # M1: DISABLED for live mode. Per-chunk diarization is
                    # too slow for real-time, and Pyannote produces unstable
                    # speaker labels across 10s chunks (it expects full audio).
                    # Segments keep speaker=None — the export/UI code treats
                    # None as "no speaker" instead of faking "Speaker 1".
                    # if hasattr(self, "_speaker_engine") and self._speaker_engine is not None:
                    #     try:
                    #         self._speaker_engine.diarize(
                    #             segments, chunk, SAMPLE_RATE, cancel
                    #         )
                    #     except Exception as e:
                    #         logger.warning("Live speaker diarization failed: %s", e)
                    #         # Continue without speaker labels - ASR text is still valid

                    # Filter out degenerate / hallucinated segments.
                    #
                    # BUG FIX (live_session.json analysis): the session ended
                    # with 8 tiny segments (0.0–0.8s) all at confidence 0.134,
                    # containing repetitive hallucinations ("Hallindul!",
                    # "Jó nén!", "Oh god!"). These are hallucinations
                    # on near-silence chunks. We drop them:
                    #   - 0-duration segments (start == end) are always invalid
                    #   - Very low confidence (<0.3) AND very short (<1.2s)
                    #     segments are almost certainly hallucinations
                    clean_segments = []
                    for seg in segments:
                        if not seg.text:
                            continue
                        seg_dur = seg.end - seg.start
                        # Drop 0-duration (degenerate) segments
                        if seg_dur <= 0.001:
                            logger.info(
                                "Live: dropped 0-duration segment at %.2fs: %r",
                                seg.start, seg.text[:50],
                            )
                            continue
                        # Drop low-confidence + very-short hallucinations
                        # (Without a confidence it is kept.)
                        seg_conf = seg.confidence
                        if seg_conf is not None and seg_conf < 0.30 and seg_dur < 1.2:
                            logger.info(
                                "Live: dropped hallucinated segment at %.2fs "
                                "(conf=%.3f, dur=%.2fs): %r",
                                seg.start, seg_conf, seg_dur, seg.text[:50],
                            )
                            continue
                        clean_segments.append(seg)
                    segments = clean_segments

                    # ── Session Accumulator ───────────────────────────────
                    # Store the chunk audio + TranscriptSegment OBJECTS for
                    # Phase 2 (finalization). Pyannote needs the full audio,
                    # and diarize() modifies the segment objects IN-PLACE
                    # (adds the speaker field). We accumulate BEFORE emitting
                    # the dicts below so the original objects are preserved.
                    self._all_segments.extend(segments)

                    # Build text from segments (no speaker labels in live mode)
                    text_parts = []
                    for seg in segments:
                        if seg.text:
                            # seg.speaker is None — just append the text.
                            text_parts.append(seg.text)
                    text = " ".join(text_parts).strip()

                    if text and text != "(no speech detected)":
                        # Emit simple text for the display
                        self.text_ready.emit(text, start_time, end_time)

                        # Also emit structured segments for export/speaker labels
                        # speaker=None (not "Speaker 1") — see M1 disable note above.
                        seg_list = [
                            {
                                "start": seg.start,
                                "end": seg.end,
                                "text": seg.text,
                                "speaker": None,
                                "words": seg.words,
                                "language": seg.language,
                                "confidence": seg.confidence,
                            }
                            for seg in segments if seg.text
                        ]
                        self.segments_ready.emit(seg_list, start_time, end_time)

                        self.status_update.emit("Transcribed.")
                    else:
                        self.status_update.emit("(no speech)")

                except Exception as e:
                    self.error.emit(f"Transcription error: {e}")
            else:
                self.msleep(50)

        # ── Phase 2: Finalization ──────────────────────────────────────
        # Run Pyannote on the FULL accumulated audio, then M2 word-level
        # speaker attribution on all segments. This produces the same
        # Conversation as offline mode — speakers are assigned consistently
        # because Pyannote sees the complete recording.
        if self._finalizing:
            self._run_finalization()

        # The engines stay loaded: they belong to the EnginePool, and a file
        # transcription may be using them right now.
        # Free the Session Accumulator (audio buffer can be large for long
        # sessions — e.g. 10min @ 16kHz = ~38MB float32). _all_segments is
        # kept cleared too so a stale worker doesn't leak references.
        self._audio_buffer = []
        self._all_segments = []
        self.status_update.emit("Transcription engine stopped.")

    def _run_finalization(self) -> None:
        """Phase 2: Run Pyannote on full audio + M2 speaker attribution.

        This is the key architectural decision: Pyannote processes the
        COMPLETE recording in one pass (never per-chunk), producing stable
        speaker IDs. The M2 algorithm (word-level speaker assignment) then
        runs on all accumulated segments — identical to offline mode.

        On completion, emits segments_final with the final segments (speakers
        filled in). If Pyannote is unavailable (pass-through fallback), emits
        the provisional segments with speaker=None (graceful degradation).
        """
        self.finalization_started.emit()

        try:
            if not self._audio_buffer or not self._all_segments:
                self.status_update.emit("No audio to diarize — skipping finalization.")
                self.segments_final.emit(self._segments_to_dicts())
                self.finalization_done.emit()
                return

            # 1. Concatenate all audio chunks into the full session audio
            full_audio = self._assemble_audio(self._audio_buffer)
            total_duration = len(full_audio) / SAMPLE_RATE
            self.status_update.emit(
                f"🔊 Running speaker diarization on {total_duration:.1f}s of audio…"
            )
            logger.info(
                "Live finalization: %d chunks, %.1fs audio, %d segments",
                len(self._audio_buffer), total_duration, len(self._all_segments),
            )

            # 2. Check if Pyannote is available (not pass-through fallback)
            if self._speaker_impl != "pyannote" or self._speaker_engine is None:
                self.status_update.emit(
                    "⚠ Speaker diarization unavailable (Pyannote not loaded). "
                    "Transcript saved without speaker labels."
                )
                logger.warning(
                    "Live finalization: speaker engine is %s (not pyannote) — "
                    "skipping diarization",
                    self._speaker_impl,
                )
                self.segments_final.emit(self._segments_to_dicts())
                self.finalization_done.emit()
                return

            # 3. Run Pyannote diarize() on the FULL audio
            # This runs Pyannote → extracts speaker turns → runs M2 word-level
            # speaker attribution (assigns speaker to each word + derives
            # segment speaker via majority vote). Modifies segments IN-PLACE.
            # The segments' timestamps are already absolute (fixed in Phase 1),
            # so the M2 algorithm (which matches word midpoints against speaker
            # turn intervals) works correctly.
            from ...pipeline.types import CancelToken
            cancel = CancelToken()

            self._speaker_engine.diarize(
                self._all_segments,  # modified in-place (speaker field added)
                full_audio,
                SAMPLE_RATE,
                cancel,
            )

            # Count unique speakers for the status message
            speakers = set()
            for seg in self._all_segments:
                if seg.speaker:
                    speakers.add(seg.speaker)

            self.status_update.emit(
                f"✅ Diarization complete — {len(speakers)} speaker(s) detected."
            )
            logger.info(
                "Live finalization complete: %d speakers detected: %s",
                len(speakers), sorted(speakers),
            )

            # 4. Emit the final segments (with speakers)
            self.segments_final.emit(self._segments_to_dicts())
            self.finalization_done.emit()

        except Exception as e:
            logger.exception("Live finalization failed")
            self.error.emit(f"Finalization failed: {e}")
            # Still emit the segments (without speakers) so the session isn't lost
            self.segments_final.emit(self._segments_to_dicts())
            self.finalization_done.emit()
        finally:
            # Free the audio buffer (can be large for long sessions)
            self._audio_buffer = []
            # Keep _all_segments for any potential retry (cleared on worker exit)

    @staticmethod
    def _assemble_audio(chunks: list) -> np.ndarray:
        """Put the chunks at their real positions, with silence in between."""
        total = max(round(t * SAMPLE_RATE) + len(c) for t, c in chunks)
        audio = np.zeros(total, dtype=np.float32)
        for t, c in chunks:
            i = round(t * SAMPLE_RATE)
            audio[i:i + len(c)] = c
        return audio

    def _segments_to_dicts(self) -> list:
        """Convert the accumulated TranscriptSegment objects to dicts for emission.

        This is the same format used by segments_ready — each dict has:
        start, end, text, speaker, words, language, confidence.
        After finalization, the speaker field is filled in (or None if
        diarization was skipped/failed).
        """
        return [
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "speaker": seg.speaker,  # None if not yet diarized, filled after Phase 2
                "words": seg.words,
                "language": seg.language,
                "confidence": seg.confidence,
            }
            for seg in self._all_segments if seg.text
        ]


# How loud a sound has to be to count as speech.
ROOMS = [("Quiet room", 0.01), ("Normal", 0.02), ("Noisy place", 0.04)]
# How long a pause (ms) ends a piece of text, and after how many seconds it
# ends at the latest, when somebody speaks without a pause.
PACES = [("Quickly, in short pieces", 400), ("Sentence by sentence", 700),
         ("In longer, more accurate pieces", 1200)]
LONGEST_PIECE = {400: 10, 700: 20, 1200: 30}


class LivePage(BasePage):
    """Live microphone transcription page."""

    def __init__(self, ctx):
        super().__init__(ctx, "Live", "Speak, and read the text as you go.")

        self._capture_worker: Optional[LiveCaptureWorker] = None
        self._transcribe_worker: Optional[LiveTranscribeWorker] = None
        self._is_recording = False
        self._start_time = 0.0
        self._engine_warning_shown = False  # Only show diarization warning once per session
        # Phase 2 (finalization) tracking — set True when segments_final is
        # received so _on_stop knows the final segments are ready for saving.
        self._finalization_complete: bool = False
        # Waveform model + widget — the waveform is an architectural component
        # (not a UI widget). It's fed the SAME PCM stream as the WAV recording
        # (no double decode), and represents the canonical recording visually.
        # During recording: PeakBuffer extracts RMS amplitude peaks incrementally.
        # After Stop: frozen — represents the completed recording.
        # Future: speaker regions, word markers, search matches, playback cursor
        # all attach as WaveformMarker overlays on this single model.
        self._waveform_model: Optional[WaveformModel] = None
        self._waveform_widget: Optional[WaveformWidget] = None
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.timeout.connect(self._update_elapsed)

        self._build_ui()

    def _build_ui(self):
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        settings = self.ctx.settings

        self._device_combo = QComboBox()
        self._fill_microphones()
        self._device_combo.currentTextChanged.connect(
            lambda name: settings.set("live_microphone", name))
        self._lang_combo = QComboBox()
        fill_languages(self._lang_combo, settings.get("live_language"))
        self._lang_combo.currentIndexChanged.connect(
            lambda _: settings.set("live_language", self._lang_combo.currentData()))
        self._room_combo = self._choice("live_silence_threshold", ROOMS)
        self._room_combo.setToolTip(
            "Quiet room: soft speech is heard too.\n"
            "Noisy place: quiet background sounds are left out; speak close to the microphone.")
        self._pace_combo = self._choice("live_pause_duration_ms", PACES)
        self._pace_combo.setToolTip(
            "Waiting longer gives the speech recognition whole sentences, so it makes fewer mistakes.")
        for n, (label, combo) in enumerate((
                ("Microphone", self._device_combo), ("Language", self._lang_combo),
                ("Surroundings", self._room_combo), ("New text appears", self._pace_combo))):
            grid.addWidget(QLabel(label), n // 2, n % 2 * 2)
            grid.addWidget(combo, n // 2, n % 2 * 2 + 1)
        self._options = QWidget()
        self._options.setLayout(grid)
        grid.setContentsMargins(0, 0, 0, 0)
        self.content_layout.addWidget(self._options)

        row = QHBoxLayout()
        row.setSpacing(10)
        self._start_btn = QPushButton("Start recording")
        self._start_btn.setObjectName("start_btn")
        self._start_btn.clicked.connect(self._on_start)
        self._pause_btn = QPushButton("Pause")
        self._pause_btn.clicked.connect(self._on_pause)
        self._stop_btn = QPushButton("Stop && save")
        self._stop_btn.setObjectName("start_btn")
        self._stop_btn.clicked.connect(self._on_stop)
        for b in (self._start_btn, self._stop_btn, self._pause_btn):
            b.setCursor(Qt.PointingHandCursor)
            row.addWidget(b)
        self._pause_btn.setMinimumHeight(36)
        self._elapsed_label = QLabel()
        self._elapsed_label.setStyleSheet("font-size: 16px; font-weight: 700;")
        row.addWidget(self._elapsed_label)
        self._status_label = QLabel()
        self._status_label.setObjectName("caption")
        self._status_label.setWordWrap(True)
        row.addWidget(self._status_label, 1)
        self.content_layout.addLayout(row)

        # The sound that is being recorded; afterwards it can be played.
        self._sound = QWidget()
        sound = QHBoxLayout(self._sound)
        sound.setContentsMargins(0, 0, 0, 0)
        self._play_btn = QPushButton("Play")
        self._play_btn.clicked.connect(self._on_play_clicked)
        sound.addWidget(self._play_btn)
        self._waveform_widget = WaveformWidget()
        self._waveform_widget.setFixedHeight(70)
        self._waveform_widget.playback_finished.connect(lambda: self._play_btn.setText("Play"))
        sound.addWidget(self._waveform_widget, 1)
        self._sound.hide()
        self.content_layout.addWidget(self._sound)

        self._panel = TranscriptPanel(
            self.ctx, "The text appears here while you speak. "
                      "Who said what is worked out when you stop.")
        self._transcript_edit = self._panel.text
        self.content_layout.addWidget(self._panel, 1)

        self._segments: list = []
        self._full_text: str = ""
        self._show_buttons(recording=False)

    def _choice(self, key: str, options: list) -> QComboBox:
        """A list of plain-language choices for a number in the settings."""
        combo = QComboBox()
        for text, value in options:
            combo.addItem(text, value)
        saved = float(self.ctx.settings.get(key))
        combo.setCurrentIndex(min(range(len(options)), key=lambda i: abs(options[i][1] - saved)))
        combo.currentIndexChanged.connect(
            lambda _: self.ctx.settings.set(key, combo.currentData()))
        return combo

    def _show_buttons(self, recording: bool) -> None:
        self._start_btn.setVisible(not recording)
        self._start_btn.setEnabled(not recording)
        for b in (self._pause_btn, self._stop_btn):
            b.setVisible(recording)
            b.setEnabled(recording)
        self._pause_btn.setText("Pause")
        self._options.setEnabled(not recording)
        self._play_btn.setVisible(not recording)

    def _fill_microphones(self) -> None:
        """Windows lists every microphone once per sound system. DirectSound
        gives the full names and accepts any sample rate."""
        self._device_combo.blockSignals(True)
        self._device_combo.clear()
        self._device_combo.addItem("The one set in Windows", None)
        try:
            import sounddevice as sd
            sd._terminate()                        # it only lists what was there
            sd._initialize()                       # when it was initialised
            apis = sd.query_hostapis()
            api = next((a for a in apis if "DirectSound" in a["name"]), apis[0])
            for i in api["devices"]:
                device = sd.query_devices(i)
                if device["max_input_channels"] > 0 and i != api["default_input_device"]:
                    self._device_combo.addItem(device["name"].strip(), i)
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not list the microphones: %s", e)
        saved = self.ctx.settings.get("live_microphone")
        self._device_combo.setCurrentIndex(max(0, self._device_combo.findText(saved)))
        self._device_combo.blockSignals(False)

    @staticmethod
    def _recording_dir(save_audio: bool, custom_dir: str) -> str:
        """Kept recordings go to the chosen folder or Music, never to Temp:
        Windows empties that."""
        import os
        import tempfile
        from PySide6.QtCore import QStandardPaths
        if not save_audio:
            return os.path.join(tempfile.gettempdir(), "vibevoice_live")
        if custom_dir and os.path.isdir(custom_dir):
            return custom_dir
        music = QStandardPaths.writableLocation(QStandardPaths.MusicLocation)
        return os.path.join(music or os.path.expanduser("~"), "VibeVoice Studio")

    @Slot(str)
    def _on_load_failed(self, error: str) -> None:
        """The engines did not load: go back to the idle state."""
        self._is_recording = False
        self._elapsed_timer.stop()
        self._waveform_widget.stop_live()
        self._sound.hide()
        self._show_buttons(recording=False)
        self._on_error(error)

    def _on_start(self):
        if self._is_recording or getattr(self, "_stopping", False):
            return
        if self._transcribe_worker is not None and self._transcribe_worker.isRunning():
            self._status_label.setText("The previous recording is still being saved.")
            return
        # A new recording starts empty; the last one is in the History.
        self._panel.show_entry(None)
        self._segments = []
        self._full_text = ""

        lang = self._lang_combo.currentData() or "auto"

        # Create the waveform model for this session. The model is fed the
        # SAME PCM stream as the capture worker's chunk buffer (no double
        # decode) — it extracts peak amplitudes for the live waveform
        # display. The model is the single source of truth for waveform
        # display across the recording lifecycle.
        self._waveform_model = WaveformModel(
            sample_rate=SAMPLE_RATE, peaks_per_second=100
        )

        # Generate a WAV output path for this session — the PCM stream will
        # be written here simultaneously with the waveform/chunk processing.
        # This is the canonical recording, used for playback after Stop.
        # Read settings: if the user disabled "live_save_audio", we still
        # write to a temp file (needed for Phase 2 Pyannote on the full audio)
        # but we DON'T persist it — it's deleted after the session.
        # If "live_audio_save_location" is set, we save there instead of temp.
        import os
        save_audio = bool(self.ctx.settings.get("live_save_audio", True))
        custom_dir = str(self.ctx.settings.get("live_audio_save_location", "") or "").strip()
        wav_dir = self._recording_dir(save_audio, custom_dir)
        os.makedirs(wav_dir, exist_ok=True)
        wav_path = os.path.join(wav_dir, f"live_{int(time.time())}.wav")
        self._wav_output_path = wav_path
        self._waveform_model.audio_path = wav_path
        self._save_audio_after_stop = save_audio

        self._waveform_widget.stop()
        self._waveform_widget.set_model(self._waveform_model)
        self._waveform_widget.start_live()
        self._sound.show()

        # Start transcribe worker first (loads model)
        self._transcribe_worker = LiveTranscribeWorker(language=lang)
        self._transcribe_worker.text_ready.connect(self._on_text_ready)
        self._transcribe_worker.segments_ready.connect(self._on_segments_ready)
        self._transcribe_worker.status_update.connect(self._on_status)
        self._transcribe_worker.engine_status.connect(self._on_engine_status)
        self._transcribe_worker.model_ready.connect(self._start_capture)
        self._transcribe_worker.error.connect(self._on_error)
        # Phase 2 (finalization) signal wiring — Pyannote on the full
        # recording + M2 speaker attribution, runs after Stop & Save.
        self._transcribe_worker.finalization_started.connect(self._on_finalization_started)
        self._transcribe_worker.segments_final.connect(self._on_segments_final)
        self._transcribe_worker.finalization_done.connect(self._on_finalization_done)
        self._transcribe_worker.load_failed.connect(self._on_load_failed)
        # No deleteLater here: _on_stop still talks to the worker after it has
        # finished. It is freed when the next recording replaces it.
        self._transcribe_worker.start()

        # Start capture worker — will be started when model_ready signal fires
        self._capture_worker = LiveCaptureWorker(
            language=lang,
            silence_threshold=self._room_combo.currentData(),
            pause_duration_ms=self._pace_combo.currentData(),
            max_chunk_duration_s=LONGEST_PIECE[self._pace_combo.currentData()],
            device=self._device_combo.currentData(),
            waveform_model=self._waveform_model,
            wav_output_path=wav_path,
        )
        self._capture_worker.chunk_ready.connect(self._on_chunk_ready)
        self._capture_worker.status_update.connect(self._on_status)
        self._capture_worker.error.connect(self._on_microphone_error)

        self._is_recording = True
        self._show_buttons(recording=True)
        self._pause_btn.setEnabled(False)          # until the microphone is on
        self._start_time = time.time()
        self._elapsed_label.setText("0:00")
        self._elapsed_timer.start(500)
        self._status_label.setText("Getting ready… Wait with speaking.")

    def _start_capture(self):
        """The engines are loaded: switch the microphone on."""
        if self._capture_worker and self._is_recording:
            self._start_time = time.time()
            self._capture_worker.start()
            self._pause_btn.setEnabled(True)
            self._status_label.setText("Listening. Speak into the microphone.")

    @Slot(str)
    def _on_microphone_error(self, error: str) -> None:
        if not self._is_recording or self._waveform_model.duration > 0:
            self._on_error(error)                  # Stop saves what there is
            return
        logger.error("Live: %s", error)
        self._transcribe_worker.stop()
        self._on_load_failed("")
        self._status_label.setText(
            "The microphone could not be switched on. Connect one, or choose another above.")
        self._fill_microphones()

    @Slot()
    def _on_pause(self):
        if self._capture_worker is None:
            return
        if self._capture_worker.is_paused:
            self._capture_worker.resume()
            self._pause_btn.setText("Pause")
            self._status_label.setText("Listening. Speak into the microphone.")
        else:
            self._capture_worker.pause()
            self._pause_btn.setText("Continue")
            self._status_label.setText("Paused. Nothing is recorded now.")

    @Slot()
    def _on_stop(self):
        """Stop recording and save the transcript.

        CRITICAL FIX (race condition): the previous implementation used
        blocking ``wait()`` calls that prevented Qt queued signals from being
        delivered. When the capture worker flushed its remaining audio buffer
        (via ``_emit_chunk("flush")`` in its ``finally`` block), the
        ``chunk_ready`` signal was queued to the main thread — but the main
        thread was blocked in ``wait()``, so ``_on_chunk_ready`` never fired.
        The flushed chunk was added to the transcribe worker's queue only
        AFTER the transcribe worker had already been stopped, so it was lost.

        The fix uses ``QApplication.processEvents()`` in a polling loop so
        queued signals (chunk_ready, text_ready, segments_ready, and the new
        Phase 2 signals finalization_started / segments_final /
        finalization_done) are delivered DURING the wait, not after. This
        ensures:
          1. The capture worker's flush chunk reaches the transcribe queue
          2. The transcribe worker processes ALL remaining chunks (including
             the flush) before Phase 2 begins
          3. Phase 1 text_ready / segments_ready signals are delivered to the
             main thread (updating self._full_text / self._segments)
          4. Phase 2 finalization_started / segments_final / finalization_done
             are delivered so self._segments is REPLACED with the final
             speaker-attributed segments before we save to history
        """

        # Guard against double-stop (user double-clicks Stop button)
        if getattr(self, "_stopping", False):
            return
        self._stopping = True
        try:
            self._stop_and_save()
        finally:
            self._stopping = False

    def _stop_and_save(self):
        from PySide6.QtWidgets import QApplication

        self._is_recording = False
        self._stop_btn.setEnabled(False)
        self._pause_btn.setEnabled(False)
        recorded_s = time.time() - self._start_time
        # Reset Phase 2 flag — clean state for this session's finalization.
        self._finalization_complete = False
        self._status_label.setText("Finishing the text…")

        # ── Step 1: Stop the capture worker ────────────────────────────
        # This causes it to exit its main loop and run the ``finally`` block
        # which flushes any remaining buffered audio via ``_emit_chunk("flush")``.
        # The flush emits ``chunk_ready`` (a queued signal to the main thread).
        # We poll with processEvents() so the signal is delivered to
        # ``_on_chunk_ready`` DURING the wait — adding the chunk to the
        # transcribe worker's queue before we stop the transcribe worker.
        if self._capture_worker:
            self._capture_worker.stop()
            capture_deadline = time.time() + 5.0  # 5s cap for capture thread
            while self._capture_worker.isRunning() and time.time() < capture_deadline:
                self._capture_worker.wait(50)  # non-blocking-ish: 50ms granularity
                QApplication.processEvents()   # deliver queued chunk_ready signals
            if self._capture_worker.isRunning():
                logger.warning("The microphone did not stop in 5 s")
                self._capture_worker.terminate()
                self._capture_worker.wait(1000)
        # Process any final signals from the capture thread
        QApplication.processEvents()

        # ── Step 2: Trigger finalization + stop the transcribe worker ───
        # ``finalize()`` sets ``_finalizing = True`` so the worker's main loop
        # (after finishing any remaining chunks, since ``_running`` is now
        # False but ``_queue`` may still have items) will call
        # ``_run_finalization()`` before exiting. This runs Pyannote on the
        # FULL accumulated audio + M2 word-level speaker attribution,
        # producing the same Conversation as offline mode.
        #
        # We poll with processEvents() so Phase 2 signals
        # (finalization_started / segments_final / finalization_done) are
        # delivered DURING the wait — replacing self._segments with the
        # final speaker-attributed segments before we save to history below.
        #
        # If the deadline passes, the provisional segments (speaker=None) are
        # saved. The thread is left to finish: terminate() can freeze Python.
        if self._transcribe_worker:
            self._transcribe_worker.finalize()  # trigger Phase 2
            self._transcribe_worker.stop()      # signal main loop to exit
            # The rest of the queue and the diarization of a long recording
            # take a while; 120 s used to cut them off.
            transcribe_deadline = time.time() + 300.0 + 2 * recorded_s
            while self._transcribe_worker.isRunning() and time.time() < transcribe_deadline:
                self._transcribe_worker.wait(50)
                QApplication.processEvents()  # deliver finalization_started / segments_final
            if self._transcribe_worker.isRunning():
                self.log("⚠️ Speaker detection is taking too long — "
                         "saving the text without speakers.")
        # Final event flush
        QApplication.processEvents()

        # ── Step 3: Wait for segments_final (if Phase 2 is still emitting) ──
        # The transcribe worker thread has exited above, but its final
        # ``segments_final.emit()`` may still be queued in the main-thread
        # event loop. Pump events briefly so ``_on_segments_final`` runs and
        # replaces ``self._segments`` with the final speaker-attributed
        # segments BEFORE we save to history below.
        #
        # In practice, segments_final is almost always delivered during Step 2's
        # processEvents() polling (the worker emits it just before exiting).
        # This step is a safety net for the rare case where the signal is still
        # queued when Step 2's loop exits. We sleep briefly between pumps to
        # avoid a tight CPU spin.
        if not self._finalization_complete:
            wait_deadline = time.time() + 2.0  # short — segments_final is already queued
            while not self._finalization_complete and time.time() < wait_deadline:
                QApplication.processEvents()
                if self._finalization_complete:
                    break
                time.sleep(0.01)  # yield CPU between event pumps
        # Final event flush — ensure ALL pending signals are processed
        QApplication.processEvents()

        # ── Finalize the waveform (freeze it — represents the completed recording) ──
        # The waveform model has been accumulating RMS peaks throughout the
        # recording. Now that the capture worker has stopped and the
        # transcribe worker has finalized (Phase 2 complete), we freeze the
        # model so no more samples can be appended, and stop the widget's
        # live update timer. The waveform remains visible on the page,
        # representing the completed recording. Future features (speaker
        # regions, word markers, playback cursor) can attach as markers.
        if self._waveform_model:
            self._waveform_model.finalize()
        self._waveform_widget.stop_live()
        self._elapsed_timer.stop()
        self._show_buttons(recording=False)
        self._play_btn.setText("Play")
        self._status_label.setText(
            "Saved. You find it later in the History." if self._full_text else
            "Nothing was heard. Check which microphone is chosen above, or choose "
            "“Quiet room” if you speak softly.")

        # Save to history
        if self._full_text:
            import uuid
            from ...store.history import HistoryEntry
            # Serialize the waveform model so the waveform persists with the
            # history entry (replayable in the History detail panel).
            waveform_data = None
            if self._waveform_model is not None:
                try:
                    waveform_data = self._waveform_model.to_serializable()
                except Exception:
                    pass  # don't fail the save if serialization fails
            language = self._lang_combo.currentData()
            if language == "auto":
                language = next((s["language"] for s in self._segments if s.get("language")), "auto")
            entry = HistoryEntry(
                id=str(uuid.uuid4()),
                timestamp=time.time(),
                filename="live_session",
                file_path=self._wav_output_path if self._save_audio_after_stop else "",
                model_id="pipeline-live",
                model_name="Canary — Live",
                language=language,
                task="transcribe",
                text=self._full_text,
                segments=self._segments,
                duration_seconds=self._waveform_model.duration or recorded_s,
                processing_seconds=time.time() - self._start_time,
                chars=len(self._full_text),
                engine="pipeline-live",
                waveform_data=waveform_data,
            )
            self.ctx.history_store.add(entry)
            self._panel.show_entry(entry)
        if not self._save_audio_after_stop:
            self._discard_recording()

    def _discard_recording(self) -> None:
        """Delete the WAV file: saving the audio is switched off."""
        import os
        self._sound.hide()
        try:
            os.remove(self._wav_output_path)
        except OSError as e:
            logger.warning("Could not delete the temporary recording: %s", e)

    @Slot()
    def _on_play_clicked(self) -> None:
        if self._waveform_widget.is_playing:
            self._waveform_widget.pause()
        else:
            self._waveform_widget.play()
        self._play_btn.setText("Pause" if self._waveform_widget.is_playing else "Play")

    @Slot(np.ndarray, float)
    def _on_chunk_ready(self, chunk: np.ndarray, start_time: float):
        """Audio chunk ready from capture worker → send to transcribe worker."""
        if self._transcribe_worker and self._transcribe_worker.isRunning():
            self._transcribe_worker.add_chunk(chunk, start_time)

    @Slot(str, float, float)
    def _on_text_ready(self, text: str, start: float, end: float):
        """New transcription text ready (simple text - no speaker labels).

        Note: _on_segments_ready will be called immediately after this with
        the structured segment data (timestamps + speakers), which REPLACES
        the simple segment added here.
        """
        # Append to transcript display
        # PySide6: QTextCursor.End is an enum on the class, not the instance
        from PySide6.QtGui import QTextCursor as _QTC
        cursor = self._transcript_edit.textCursor()
        cursor.movePosition(_QTC.MoveOperation.End)
        if self._transcript_edit.toPlainText():
            cursor.insertText(" ")
        cursor.insertText(text)
        self._transcript_edit.setTextCursor(cursor)
        self._transcript_edit.ensureCursorVisible()

        # Store a placeholder segment (will be replaced by _on_segments_ready)
        # M1: speaker=None (not "Speaker 1") — live mode doesn't do diarization.
        self._segments.append({
            "start": start,
            "end": end,
            "text": text,
            "speaker": None,
            "placeholder": True,
        })
        self._full_text = self._transcript_edit.toPlainText()

    @Slot(list, float, float)
    def _on_segments_ready(self, segments: list, start: float, end: float):
        """Structured segments ready (with timestamps + speaker labels).

        This is called AFTER _on_text_ready. We remove the placeholder
        segment that _on_text_ready added (matching by start time) and
        replace it with the structured segments that include speaker labels
        and per-segment timestamps.
        """
        if not segments:
            return

        # Remove the placeholder segment(s) that _on_text_ready just added
        # (they have start time == this chunk's start time)
        self._segments = [s for s in self._segments if not s.get("placeholder")]

        # Add the structured segments (with real timestamps + speakers)
        self._segments.extend(segments)

        # Re-sort by start time (in case of any ordering issues)
        self._segments.sort(key=lambda s: s["start"])

    # ============================================================ PHASE 2
    # Finalization signal handlers — run after Stop & Save triggers
    # ``LiveTranscribeWorker.finalize()``. The worker then runs
    # ``_run_finalization()`` which calls Pyannote on the FULL recording +
    # M2 word-level speaker attribution (identical to offline mode), and
    # emits these three signals in order:
    #   1. finalization_started — UI shows "Running diarization…"
    #   2. segments_final — REPLACE provisional segments with final ones
    #   3. finalization_done — Phase 2 fully complete
    # ================================================================
    @Slot()
    def _on_finalization_started(self) -> None:
        """Phase 2 has begun — Pyannote is running on the full recording."""
        self._status_label.setText("Working out who said what…")
        self._finalization_complete = False

    @Slot(list)
    def _on_segments_final(self, final_segments: list) -> None:
        """Phase 2 complete — replace provisional segments with final ones.

        The final segments have speaker labels filled in by Pyannote + M2.
        We REPLACE self._segments (not append) and re-render the transcript
        display with speaker labels. We also add speaker region markers to
        the waveform model so the waveform shows colored speaker regions.
        """
        self._segments = final_segments
        # Rebuild full text from final segments
        self._full_text = " ".join(
            seg.get("text", "") for seg in final_segments if seg.get("text")
        ).strip()
        # Re-render the transcript display with speaker labels
        self._transcript_edit.setHtml(tr.to_html(final_segments))
        self._finalization_complete = True
        # Add speaker region markers to the waveform model. Each segment with
        # a speaker label becomes a colored region on the waveform. The marker
        # system is extensible — future features (word timestamps, search
        # matches, bookmarks) attach the same way.
        if self._waveform_model is not None:
            from ...audio import WaveformMarker
            # Clear any old markers (from a previous finalization attempt)
            self._waveform_model.clear_markers("speaker")
            colors = {name: tr.COLORS[i % len(tr.COLORS)]
                      for i, name in enumerate(tr.speakers(final_segments))}
            for seg in final_segments:
                speaker = seg.get("speaker")
                if not speaker:
                    continue
                start = seg.get("start", 0.0)
                end = seg.get("end", 0.0)
                self._waveform_model.add_marker(WaveformMarker(
                    start_time=float(start),
                    end_time=float(end),
                    marker_type="speaker",
                    color=colors[speaker],
                    label=speaker,
                ))
            self._waveform_widget.update()

    @Slot()
    def _on_finalization_done(self) -> None:
        """Phase 2 fully complete (segments_final already emitted)."""
        # This is a secondary signal — the main work happens in _on_segments_final.
        # We use it to update the status label if segments_final somehow wasn't
        # received (edge case).
        if not self._finalization_complete:
            self._finalization_complete = True

    @Slot(str)
    def _on_status(self, message: str):
        logger.info("Live: %s", message)

    @Slot(dict)
    def _on_engine_status(self, status: dict):
        if status.get("speaker") == "pass-through":
            logger.warning("Live: speakers are not told apart: %s", status.get("speaker_error"))
            self.log("Speakers will not be told apart. See Settings, Speaker recognition.")

    @Slot(str)
    def _on_error(self, error: str):
        self._status_label.setText(f"Something went wrong: {error}")
        logger.error("Live: %s", error)

    @Slot()
    def _update_elapsed(self):
        # The model counts what was really recorded, without the pauses.
        self._elapsed_label.setText(tr.clock(self._waveform_model.duration))
        if self._capture_worker.isRunning() or speech_model.is_installed():
            return
        self._status_label.setText(
            f"Downloading the speech model, {speech_model.percent()}% of "
            f"{speech_model.SIZE_TEXT} (only the first time)")

    def refresh(self):
        worker = self._capture_worker
        if not self._is_recording and not (worker and worker.isRunning()):
            self._fill_microphones()       # one may have been connected since

    # Recording goes on when the window is minimised or another page is shown.
    # MainWindow.closeEvent calls shutdown() when the application closes.
    def shutdown(self) -> None:
        """Finish and save a running recording before the application exits."""
        if self._is_recording:
            self._on_stop()

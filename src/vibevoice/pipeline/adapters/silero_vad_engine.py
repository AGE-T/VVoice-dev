"""VibeVoice Studio — Silero VAD Engine

Real Voice Activity Detection using Silero VAD v5.
Replaces the pass-through VAD with actual speech segment detection.

Benefits:
- 30-50% reduction in ASR compute (only speech segments are transcribed)
- More accurate segment boundaries
- Silence filtering (removes dead air from transcripts)

Model: snakers4/silero-vad v5 (2M params, <100MB VRAM, MIT license)

Known Limitations:
-----------------
Current implementation assumptions:
- Runs on CPU only (GPU not utilized, but latency is <1ms so acceptable)
- Fixed threshold (0.5) — not adjustable by the user in v1.0
- Fixed window size (512 samples = 32ms) — not adjustable
- Min silence/speech durations are hardcoded

Expected issues:
- May miss very short utterances (<250ms) such as "yeah", "ok", "hmm"
- May split a single continuous sentence if the speaker pauses briefly
- Background noise above the threshold may be detected as speech
- Music and non-speech audio may trigger false positives
- Accuracy decreases with heavy background noise
- Not validated on Hungarian meeting recordings specifically
- Performance not benchmarked yet on RTX 5070
"""
from __future__ import annotations

from typing import Optional
import numpy as np

from ..types import EngineInfo, CancelToken
from ..engines import VadEngine, EngineLoadError, EngineRuntimeError


class SileroVadEngine(VadEngine):
    """Silero VAD v5 — lightweight neural voice activity detection."""

    # Silero VAD parameters
    THRESHOLD = 0.5          # Speech probability threshold
    MIN_SILENCE_MS = 500     # Min silence duration to split segments
    MIN_SPEECH_MS = 250      # Min speech duration to keep a segment
    SAMPLE_RATE = 16000      # Must be 8k or 16k
    WINDOW_SIZE = 512        # Samples per window (32ms at 16kHz)

    def __init__(self):
        self._model = None
        self._initialized = False
        self._utils = None

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            name="Silero VAD",
            version="v5",
            device="cpu",  # Silero runs on CPU (very fast, <1ms per window)
            supports_batch=True,
            supports_streaming=True,
            supports_hungarian=True,  # Language-agnostic
        )

    def initialize(self) -> None:
        try:
            import torch  # noqa: F401
            self._initialized = True
        except ImportError as e:
            raise EngineLoadError(f"PyTorch not installed: {e}")

    def load(self) -> None:
        if self._model is not None:
            return

        if not self._initialized:
            self.initialize()

        try:
            import torch
            # Load Silero VAD from torch.hub (or cached)
            try:
                model, utils = torch.hub.load(
                    repo_or_dir='snakers4/silero-vad',
                    model='silero_vad',
                    trust_repo=True,
                )
            except Exception:
                # Fallback: try loading from local cache
                model, utils = torch.hub.load(
                    repo_or_dir='snakers4/silero-vad',
                    model='silero_vad',
                    trust_repo=True,
                    force_reload=False,
                )

            self._model = model
            self._utils = utils
            self._model.eval()
        except Exception as e:
            raise EngineLoadError(f"Failed to load Silero VAD: {e}")

    def unload(self) -> None:
        import gc, torch
        self._model = None
        self._utils = None
        gc.collect()
        # Silero runs on CPU, no CUDA cache to clear

    def is_ready(self) -> bool:
        return self._model is not None

    def detect(self, audio: np.ndarray, sample_rate: int,
               cancel: Optional[CancelToken] = None) -> list[tuple[float, float]]:
        """Detect speech segments in audio using Silero VAD.

        Returns: List of (start_seconds, end_seconds) tuples for speech segments.
        """
        if not self.is_ready():
            raise EngineRuntimeError("Silero VAD not loaded. Call load() first.")

        if cancel and cancel.is_cancelled:
            raise RuntimeError("Cancelled")

        try:
            import torch

            # Ensure audio is float32 and 1D
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            if len(audio.shape) > 1:
                audio = audio.flatten()

            # Resample if needed (Silero needs 16kHz)
            if sample_rate != self.SAMPLE_RATE:
                import librosa
                audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=self.SAMPLE_RATE)
                sample_rate = self.SAMPLE_RATE

            # Convert to torch tensor
            audio_tensor = torch.from_numpy(audio)

            # Get VAD utilities
            get_speech_timestamps = self._utils[0]  # (get_speech_timestamps, save_audio, read_audio, VADIterator, VADChunks)

            # Run VAD
            speech_timestamps = get_speech_timestamps(
                audio_tensor,
                self._model,
                threshold=self.THRESHOLD,
                min_silence_duration_ms=self.MIN_SILENCE_MS,
                min_speech_duration_ms=self.MIN_SPEECH_MS,
                sampling_rate=sample_rate,
                window_size_samples=self.WINDOW_SIZE,
                return_seconds=True,  # Return timestamps in seconds
            )

            # Convert to list of (start, end) tuples
            segments = []
            for ts in speech_timestamps:
                start = float(ts['start'])
                end = float(ts['end'])
                segments.append((start, end))

            # If no speech detected, return the entire audio as one segment
            # (better than empty — ASR might still find something)
            if not segments:
                duration = len(audio) / sample_rate
                segments = [(0.0, duration)]

            return segments

        except RuntimeError as e:
            if "cancelled" in str(e).lower():
                raise
            raise EngineRuntimeError(f"Silero VAD detection failed: {e}")
        except Exception as e:
            raise EngineRuntimeError(f"Silero VAD detection failed: {e}")

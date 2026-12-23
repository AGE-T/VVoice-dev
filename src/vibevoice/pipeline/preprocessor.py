"""
VibeVoice Studio — Audio Preprocessor

Resamples, converts to mono, and normalizes audio.
v1.0: Resample + mono + peak normalization.
v2.0: Optional noise reduction.
"""
from __future__ import annotations

import numpy as np


class AudioPreprocessor:
    """Lightweight audio preprocessing stage."""

    @staticmethod
    def process(audio: np.ndarray, sample_rate: int,
                target_sr: int = 16000) -> tuple[np.ndarray, int]:
        """Preprocess audio: resample, mono, normalize.

        Args:
            audio: input audio (any shape, any sample rate)
            sample_rate: input sample rate
            target_sr: target sample rate (default 16000)

        Returns:
            (preprocessed_audio, target_sr) — (N,) float32 mono at target_sr
        """
        # Convert to float32
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Mono conversion (if stereo or multi-channel)
        if len(audio.shape) > 1:
            audio = audio.mean(axis=-1)

        # Resample if needed
        if sample_rate != target_sr:
            try:
                import librosa
                audio = librosa.resample(
                    audio, orig_sr=sample_rate, target_sr=target_sr
                )
            except ImportError:
                ratio = target_sr / sample_rate
                new_len = int(len(audio) * ratio)
                indices = np.linspace(0, len(audio) - 1, new_len)
                audio = np.interp(indices, np.arange(len(audio)), audio)
            sample_rate = target_sr

        # Peak normalization to [-1.0, 1.0]
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val

        return audio, sample_rate

    @staticmethod
    def load_file(path: str, target_sr: int = 16000) -> tuple[np.ndarray, int]:
        """Load an audio file and preprocess it.

        Args:
            path: path to audio file
            target_sr: target sample rate

        Returns:
            (preprocessed_audio, target_sr)
        """
        import librosa
        audio, sr = librosa.load(path, sr=target_sr, mono=True)
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val
        return audio, target_sr

"""PeakBuffer — extracts amplitude peaks from a PCM stream for waveform display.

This is NOT a copy of the audio — it's a downsampled representation (RMS
amplitude per time slice). The PCM stream is simultaneously written to the
WAV file (canonical source) and fed to this buffer for peak extraction.

Memory: O(recording_duration / peak_resolution).
For a 60-min recording at 100 peaks/sec = 360,000 peaks × 4 bytes = 1.4MB.

Thread safety: append_samples() is called from the audio capture thread.
get_peaks() is called from the UI thread (paintEvent). Python's GIL makes
list.append() atomic, and we return a snapshot (copy) from get_peaks(), so
no explicit lock is needed.
"""
from __future__ import annotations

import numpy as np


class PeakBuffer:
    """Extracts RMS amplitude peaks from a PCM audio stream.
    
    The buffer accumulates incoming samples and computes one peak (RMS
    amplitude) per `samples_per_peak` samples. Peaks are stored as float32
    values in [0.0, 1.0].
    
    Usage:
        buffer = PeakBuffer(sample_rate=16000, peaks_per_second=100)
        # In audio callback:
        buffer.append_samples(pcm_chunk)
        # In UI render:
        peaks = buffer.get_peaks(start=0.0, end=30.0)
    """
    
    def __init__(self, sample_rate: int = 16000, peaks_per_second: int = 100):
        self._sample_rate = sample_rate
        self._peaks_per_second = peaks_per_second
        self._samples_per_peak = max(1, sample_rate // peaks_per_second)
        self._peaks: list[float] = []
        self._pending: list[np.ndarray] = []
        self._pending_count: int = 0
    
    def append_samples(self, samples: np.ndarray) -> None:
        """Feed incoming PCM samples. Called from the audio capture thread.
        
        This is the SAME stream that's written to the WAV file — no double decoding.
        Samples should be float32 in [-1.0, 1.0] range (mono).
        """
        if samples.size == 0:
            return
        
        # Ensure float32
        if samples.dtype != np.float32:
            samples = samples.astype(np.float32)
        if samples.ndim > 1:
            samples = samples.flatten()
        
        self._pending.append(samples)
        self._pending_count += samples.size
        
        # Process complete peaks
        while self._pending_count >= self._samples_per_peak:
            # Concatenate pending samples
            combined = np.concatenate(self._pending)
            # Extract one peak's worth of samples
            peak_samples = combined[:self._samples_per_peak]
            remainder = combined[self._samples_per_peak:]
            
            # Compute PEAK amplitude (absolute max) — NOT RMS.
            # RMS of speech is typically 0.05-0.15, which makes the waveform
            # look flat. Peak amplitude (abs max) better represents the visual
            # "loudness" of each time slice and fills the canvas height.
            peak = float(np.max(np.abs(peak_samples)))
            # Clamp to [0.0, 1.0]
            peak = min(1.0, max(0.0, peak))
            self._peaks.append(peak)
            
            # Store remainder
            if remainder.size > 0:
                self._pending = [remainder]
                self._pending_count = remainder.size
            else:
                self._pending = []
                self._pending_count = 0
    
    def get_peaks(self, start: float = 0.0, end: float | None = None) -> np.ndarray:
        """Get amplitude peaks for a time range.
        
        Args:
            start: start time in seconds
            end: end time in seconds (None = up to the latest peak)
        
        Returns:
            numpy array of float32 peak values in [0.0, 1.0]
        """
        if not self._peaks:
            return np.empty(0, dtype=np.float32)
        
        start_idx = int(start * self._peaks_per_second)
        if end is None:
            end_idx = len(self._peaks)
        else:
            end_idx = min(len(self._peaks), int(end * self._peaks_per_second))
        
        start_idx = max(0, min(start_idx, len(self._peaks)))
        end_idx = max(start_idx, min(end_idx, len(self._peaks)))
        
        # Return a copy (snapshot) — safe for cross-thread reads
        return np.array(self._peaks[start_idx:end_idx], dtype=np.float32)
    
    @property
    def total_duration(self) -> float:
        """Total duration of buffered audio in seconds."""
        return len(self._peaks) / self._peaks_per_second
    
    @property
    def peak_count(self) -> int:
        """Number of peaks stored."""
        return len(self._peaks)
    
    @property
    def peaks_per_second(self) -> int:
        return self._peaks_per_second
    
    def to_serializable(self) -> dict:
        """Export peaks for persistence (attach to Conversation metadata)."""
        return {
            "peaks": list(self._peaks),
            "sample_rate": self._sample_rate,
            "peaks_per_second": self._peaks_per_second,
        }
    
    @classmethod
    def from_serializable(cls, data: dict) -> "PeakBuffer":
        """Reconstruct a PeakBuffer from serialized data."""
        buf = cls(
            sample_rate=data.get("sample_rate", 16000),
            peaks_per_second=data.get("peaks_per_second", 100),
        )
        buf._peaks = list(data.get("peaks", []))
        return buf
    
    def clear(self) -> None:
        """Clear all peaks (for a new recording session)."""
        self._peaks = []
        self._pending = []
        self._pending_count = 0

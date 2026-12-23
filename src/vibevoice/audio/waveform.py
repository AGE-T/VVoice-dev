"""WaveformModel — the waveform data model, attached to a Conversation or Live Session.

Lifecycle:
- During Live recording: PeakBuffer feeds it incrementally
- After Stop: frozen (represents the completed recording)
- Attached to Conversation: persists with the session

This is the SINGLE waveform for the entire recording lifecycle.
Future features (speaker regions, word markers, playback cursor) attach as markers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .peak_buffer import PeakBuffer


@dataclass
class WaveformMarker:
    """Base class for waveform overlays. Designed for future features.
    
    Each marker represents a visual overlay on the waveform:
    - "speaker": colored region for a speaker turn
    - "word": vertical line at a word's start time
    - "search": highlighted region matching a search query
    - "bookmark": user-placed bookmark
    - "playback_cursor": moving cursor during playback
    - "vad": speech/silence boundary
    """
    start_time: float
    end_time: float
    marker_type: str
    color: str = "#d0bcff"
    label: str = ""
    data: dict = field(default_factory=dict)  # type-specific payload


class WaveformModel:
    """The waveform data model for a recording.
    
    During recording: PeakBuffer feeds it incrementally (append_samples).
    After recording: frozen (finalize), markers can be added.
    
    This model is the single source of truth for waveform display. The same
    model is reused across Live Recording, Playback, and Conversation Review.
    """
    
    def __init__(self, sample_rate: int = 16000, peaks_per_second: int = 100):
        self._peak_buffer = PeakBuffer(sample_rate, peaks_per_second)
        self._markers: list[WaveformMarker] = []
        self._is_final: bool = False
        # Path to the canonical WAV recording (set by LiveCaptureWorker when
        # recording starts). Used for playback. None for offline transcriptions
        # (no WAV file exists) or before recording starts.
        self.audio_path: Optional[str] = None
    
    def append_samples(self, samples: np.ndarray) -> None:
        """Called during recording. Forwards to PeakBuffer.
        
        Thread-safe: called from the audio capture thread.
        """
        if not self._is_final:
            self._peak_buffer.append_samples(samples)
    
    def finalize(self) -> None:
        """Called on Stop. Freezes the waveform — no more samples can be appended."""
        self._is_final = True
    
    @property
    def is_final(self) -> bool:
        """True if recording has stopped (waveform is frozen)."""
        return self._is_final
    
    @property
    def duration(self) -> float:
        """Total duration of the recording in seconds."""
        return self._peak_buffer.total_duration
    
    @property
    def peak_count(self) -> int:
        return self._peak_buffer.peak_count
    
    def get_peaks(self, start: float = 0.0, end: float | None = None) -> np.ndarray:
        """Get amplitude peaks for a time range."""
        return self._peak_buffer.get_peaks(start, end)
    
    def add_marker(self, marker: WaveformMarker) -> None:
        """Add a visual overlay marker (speaker region, word, search match, etc.)."""
        self._markers.append(marker)
    
    def add_markers(self, markers: list[WaveformMarker]) -> None:
        """Add multiple markers at once."""
        self._markers.extend(markers)
    
    def get_markers(self, marker_type: str | None = None) -> list[WaveformMarker]:
        """Get markers, optionally filtered by type."""
        if marker_type is None:
            return list(self._markers)
        return [m for m in self._markers if m.marker_type == marker_type]
    
    def clear_markers(self, marker_type: str | None = None) -> None:
        """Clear markers, optionally filtered by type."""
        if marker_type is None:
            self._markers = []
        else:
            self._markers = [m for m in self._markers if m.marker_type != marker_type]
    
    def to_serializable(self) -> dict:
        """Export the model for persistence (attach to Conversation metadata)."""
        return {
            "peak_buffer": self._peak_buffer.to_serializable(),
            "markers": [
                {
                    "start_time": m.start_time,
                    "end_time": m.end_time,
                    "marker_type": m.marker_type,
                    "color": m.color,
                    "label": m.label,
                    "data": m.data,
                }
                for m in self._markers
            ],
            "is_final": self._is_final,
            "audio_path": self.audio_path,  # WAV file path for playback
        }
    
    @classmethod
    def from_serializable(cls, data: dict) -> "WaveformModel":
        """Reconstruct a WaveformModel from serialized data."""
        pb_data = data.get("peak_buffer", {})
        model = cls(
            sample_rate=pb_data.get("sample_rate", 16000),
            peaks_per_second=pb_data.get("peaks_per_second", 100),
        )
        model._peak_buffer = PeakBuffer.from_serializable(pb_data)
        model._markers = [
            WaveformMarker(
                start_time=m["start_time"],
                end_time=m["end_time"],
                marker_type=m["marker_type"],
                color=m.get("color", "#d0bcff"),
                label=m.get("label", ""),
                data=m.get("data", {}),
            )
            for m in data.get("markers", [])
        ]
        model._is_final = data.get("is_final", True)
        model.audio_path = data.get("audio_path")  # WAV file path for playback
        return model

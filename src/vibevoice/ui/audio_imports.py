"""VibeVoice Studio — Safe audio widget imports for UI pages.

This module provides lazy accessors for the Qt-dependent audio components
(WaveformWidget). The data-layer components (PeakBuffer, WaveformModel) are
importable directly from vibevoice.audio — they have no PySide6 dependency.

The Qt-dependent components require PySide6, which is always available in the
desktop app but not in headless test environments. Using these accessors
ensures UI pages import gracefully even if PySide6 is somehow missing.
"""
from __future__ import annotations

from typing import Optional


def get_waveform_widget():
    """Return the WaveformWidget class, or None if PySide6 is unavailable."""
    try:
        from ..audio.waveform_widget import WaveformWidget
        return WaveformWidget
    except ImportError:
        return None


def get_waveform_model():
    """Return the WaveformModel class (always available — no PySide6 needed)."""
    from ..audio.waveform import WaveformModel
    return WaveformModel


def get_waveform_marker():
    """Return the WaveformMarker class (always available — no PySide6 needed)."""
    from ..audio.waveform import WaveformMarker
    return WaveformMarker

"""VibeVoice Studio — Audio Infrastructure

Reusable audio components: waveform rendering, peak extraction, playback.
These are architectural components, not UI widgets — they're designed to be
reused across Live Recording, Playback, Conversation Review, Export Preview,
and future features.

The data-layer components (PeakBuffer, WaveformModel, WaveformMarker) have NO
PySide6 dependency and can be imported anywhere. The rendering/widget components
(WaveformRenderer, WaveformWidget) require PySide6 and are imported lazily.
"""
from .peak_buffer import PeakBuffer
from .waveform import WaveformModel, WaveformMarker

# Qt-dependent components — imported lazily so the data layer works headless.
# When PySide6 is available, `from vibevoice.audio import WaveformWidget` works.
# When PySide6 is not available, only the data-layer imports succeed.
try:
    from .waveform_renderer import WaveformRenderer
    from .waveform_widget import WaveformWidget
except ImportError:
    WaveformRenderer = None  # type: ignore[assignment,misc]
    WaveformWidget = None    # type: ignore[assignment,misc]

__all__ = ["PeakBuffer", "WaveformModel", "WaveformMarker", "WaveformRenderer", "WaveformWidget"]

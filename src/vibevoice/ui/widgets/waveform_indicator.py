"""
VibeVoice Studio — Waveform Indicator

Animated equalizer-style waveform indicator.
Replaces the static pulsing dot with a professional audio visualization.

Shows 9 vertical bars that pulse at different phases — similar to the
web UI's CSS animation but rendered with QPainter.
"""
from __future__ import annotations
import math
from PySide6.QtCore import Qt, QTimer, QSize
from PySide6.QtGui import QPainter, QColor
from PySide6.QtWidgets import QWidget


class WaveformIndicator(QWidget):
    """Animated waveform indicator — 9 pulsing bars.

    Used in the action bar to show that transcription is running.
    """

    # Bar configuration — heights as percentage, delays in seconds
    BAR_HEIGHTS = [30, 67, 34, 71, 38, 75, 42, 79, 46]
    BAR_DELAYS = [0.0, 0.18, 0.36, 0.54, 0.72, 0.9, 1.08, 1.26, 1.44]
    BAR_PERIODS = [1.1, 1.45, 1.8, 1.1, 1.45, 1.8, 1.1, 1.45, 1.8]

    def __init__(self, color: str = "#d0bcff", parent=None):
        super().__init__(parent)
        self._color = QColor(color)
        self._t = 0.0
        self._running = False

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(50)  # 20fps

        self.setFixedSize(QSize(36, 24))

    def _tick(self):
        if self._running:
            self._t += 0.05
            self.update()

    def start(self):
        """Start the waveform animation."""
        self._running = True
        self.setVisible(True)

    def stop(self):
        """Stop the waveform animation."""
        self._running = False
        self.setVisible(False)

    def set_color(self, color: str):
        """Set the bar color."""
        self._color = QColor(color)
        self.update()

    def paintEvent(self, event):
        if not self._running:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        bar_width = 2
        gap = 2
        total_width = len(self.BAR_HEIGHTS) * (bar_width + gap) - gap
        x_offset = (self.width() - total_width) // 2

        for i, base_height in enumerate(self.BAR_HEIGHTS):
            phase = self._t - self.BAR_DELAYS[i]
            period = self.BAR_PERIODS[i]
            pulse = 0.5 + 0.5 * math.sin(phase * 2 * math.pi / period)

            h = max(1, int(base_height * pulse * self.height() / 100))
            x = x_offset + i * (bar_width + gap)
            y = (self.height() - h) // 2

            color = QColor(self._color)
            color.setAlphaF(0.4 + 0.5 * pulse)

            painter.setBrush(color)
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(x, y, bar_width, h, 1, 1)

"""WaveformRenderer — renders a WaveformModel to a QPainter.

Rendering strategy:
- QPainter-based (direct paint on QWidget, no pixmap memory overhead)
- Viewport-based: only render the visible time range
- Peak-to-pixel mapping: for long recordings, aggregate peaks per pixel column
  (take the max); for zoomed views, one peak per pixel column
- Color: configurable (default emerald), with optional center line

Performance: O(canvas_width), not O(recording_duration). A 2-hour recording
renders as fast as a 2-minute recording.
"""
from __future__ import annotations

import numpy as np

from .waveform import WaveformModel


class WaveformRenderer:
    """Renders a WaveformModel to a QPainter.
    
    The renderer is stateless — it reads from the model and draws to the
    painter. This makes it safe to reuse across multiple widgets.
    """
    
    def __init__(self, color: str = "#10b981", center_line: bool = True):
        self._color = color
        self._center_line = center_line
    
    def render(
        self,
        painter,  # QPainter
        model: WaveformModel,
        viewport_start: float,
        viewport_end: float,
        width: int,
        height: int,
    ) -> None:
        """Render the waveform to the painter.
        
        Args:
            painter: QPainter to draw on
            model: WaveformModel containing the peaks
            viewport_start: visible time range start (seconds)
            viewport_end: visible time range end (seconds)
            width: canvas width in pixels
            height: canvas height in pixels
        """
        from PySide6.QtGui import QColor, QPen, QBrush, QPainterPath
        from PySide6.QtCore import QRectF
        
        if width <= 0 or height <= 0 or viewport_end <= viewport_start:
            return
        
        # Get peaks for the viewport
        peaks = model.get_peaks(viewport_start, viewport_end)
        if peaks.size == 0:
            # No audio yet — draw a flat center line
            if self._center_line:
                pen = QPen(QColor("#30363d"), 1)
                painter.setPen(pen)
                mid_y = height / 2
                painter.drawLine(0, int(mid_y), width, int(mid_y))
            return
        
        # AUTO-NORMALIZATION: scale peaks so the loudest peak fills ~90% of the
        # canvas height. Without this, even peak-amplitude values (which are
        # typically 0.1-0.5 for speech) make the waveform look flat. We use a
        # running max over the VISIBLE peaks (not the entire recording) so the
        # normalization adapts to the viewport — zooming into a quiet section
        # shows its detail, zooming into a loud section shows its detail.
        max_peak = float(np.max(peaks))
        if max_peak < 0.001:
            # All silence in this viewport — draw a flat line
            if self._center_line:
                pen = QPen(QColor("#30363d"), 1)
                painter.setPen(pen)
                mid_y = height / 2
                painter.drawLine(0, int(mid_y), width, int(mid_y))
            return
        # Scale factor: loudest peak → 90% of max_bar_height
        scale = 0.9 / max_peak
        
        # Map peaks to pixel columns
        # If we have more peaks than pixels, aggregate (take max per column)
        # If fewer peaks than pixels, each peak gets multiple pixels (wider bars)
        bar_color = QColor(self._color)
        pen = QPen(bar_color, 1)
        painter.setPen(pen)
        
        mid_y = height / 2.0
        max_bar_height = height / 2.0 - 2  # 2px margin top/bottom
        
        if peaks.size <= width:
            # One peak per pixel column (or wider bars)
            pixels_per_peak = max(1, width / peaks.size)
            for i, peak in enumerate(peaks):
                x = int(i * pixels_per_peak)
                # Apply normalization scale, clamp to max_bar_height
                bar_h = max(1.0, min(max_bar_height, float(peak) * scale * max_bar_height))
                # Draw centered vertical bar
                painter.drawLine(x, int(mid_y - bar_h), x, int(mid_y + bar_h))
        else:
            # Aggregate peaks: take max per pixel column
            peaks_per_pixel = peaks.size / width
            for x in range(width):
                start_idx = int(x * peaks_per_pixel)
                end_idx = max(start_idx + 1, int((x + 1) * peaks_per_pixel))
                end_idx = min(end_idx, peaks.size)
                if start_idx < end_idx:
                    peak = float(np.max(peaks[start_idx:end_idx]))
                else:
                    peak = 0.0
                # Apply normalization scale (same as the non-aggregated path)
                bar_h = max(1.0, min(max_bar_height, peak * scale * max_bar_height))
                painter.drawLine(x, int(mid_y - bar_h), x, int(mid_y + bar_h))
        
        # Draw center line
        if self._center_line:
            pen = QPen(QColor("#30363d"), 1)
            painter.setPen(pen)
            painter.drawLine(0, int(mid_y), width, int(mid_y))
    
    def render_markers(
        self,
        painter,
        model: WaveformModel,
        viewport_start: float,
        viewport_end: float,
        width: int,
        height: int,
    ) -> None:
        """Render marker overlays on top of the waveform.
        
        This is called AFTER render() to draw speaker regions, word markers, etc.
        Currently draws colored background regions for "speaker" markers and
        vertical lines for point markers ("word", "bookmark", "playback_cursor").
        """
        from PySide6.QtGui import QColor, QPen, QBrush
        from PySide6.QtCore import QRectF
        
        if width <= 0 or viewport_end <= viewport_start:
            return
        
        viewport_duration = viewport_end - viewport_start
        if viewport_duration <= 0:
            return
        
        for marker in model.get_markers():
            # Skip markers outside the viewport
            if marker.end_time < viewport_start or marker.start_time > viewport_end:
                continue
            
            x_start = int(((marker.start_time - viewport_start) / viewport_duration) * width)
            x_end = int(((marker.end_time - viewport_start) / viewport_duration) * width)
            x_start = max(0, x_start)
            x_end = min(width, x_end)
            
            if marker.marker_type in ("speaker", "vad", "search"):
                # Draw a semi-transparent colored region
                color = QColor(marker.color)
                color.setAlpha(40)  # transparent background
                painter.fillRect(QRectF(x_start, 0, max(1, x_end - x_start), height), color)
                
                # Draw a thin border line at the start
                border_color = QColor(marker.color)
                border_color.setAlpha(120)
                pen = QPen(border_color, 1)
                painter.setPen(pen)
                painter.drawLine(x_start, 0, x_start, height)
            else:
                # Point marker (word, bookmark, playback_cursor) — vertical line
                color = QColor(marker.color)
                pen = QPen(color, 2)
                painter.setPen(pen)
                painter.drawLine(x_start, 0, x_start, height)

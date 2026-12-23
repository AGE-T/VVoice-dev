"""WaveformWidget — Qt widget that displays a WaveformModel + playback controls.

During recording: grows continuously (new peaks appended on timer)
After recording: static (can be scrolled/zoomed) + play/pause button

The widget supports audio playback of the recorded WAV file via QMediaPlayer.
A playback cursor (vertical line) shows the current position during playback.
Clicking on the waveform seeks to that position.
"""
from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal, QUrl
from PySide6.QtGui import QPainter, QColor, QPen
from PySide6.QtWidgets import QWidget

from .waveform import WaveformModel
from .waveform_renderer import WaveformRenderer


class WaveformWidget(QWidget):
    """Qt widget that displays a waveform with optional playback controls.
    
    During recording: call start_live() to begin continuous updates.
    After recording: call stop_live() to freeze; the widget can then be
    played back (if the model has an audio_path), scrolled/zoomed.
    
    The widget owns NO data — it reads from a WaveformModel. Multiple widgets
    can share the same model (e.g. a mini preview + a full timeline).
    """
    
    # Signal emitted when the user clicks on the waveform (seek playback)
    clicked = Signal(float)  # time in seconds
    playback_finished = Signal()
    
    def __init__(self, parent=None, color: str = "#d0bcff"):
        super().__init__(parent)
        self._model: Optional[WaveformModel] = None
        self._renderer = WaveformRenderer(color=color)
        self._viewport_start: float = 0.0
        self._viewport_end: float = 30.0  # show 30s by default
        self._auto_scroll: bool = True  # auto-scroll to show latest during recording
        self._min_height: int = 80
        
        # Playback state
        self._playback_position: float = 0.0  # current playback position (seconds)
        self._is_playing: bool = False
        self._media_player = None  # QMediaPlayer (lazy-initialized)
        
        # Update timer for live recording (30fps) + playback cursor
        self._update_timer = QTimer(self)
        self._update_timer.timeout.connect(self._on_timer)
        
        # Enable mouse tracking for hover/click
        self.setMouseTracking(True)
        self.setMinimumHeight(self._min_height)
        
        # Dark background
        self.setStyleSheet("background-color: #0F0F0F; border: 1px solid #333333; border-radius: 10px;")
    
    def set_model(self, model: WaveformModel) -> None:
        """Set the waveform model to display."""
        self._model = model
        # Set viewport to show the full recording (or first 30s if longer)
        duration = model.duration if model else 0.0
        self._viewport_end = max(30.0, duration)
        self._viewport_start = max(0.0, self._viewport_end - 30.0)
        # Stop any ongoing playback
        self._stop_playback()
        self.update()
    
    def start_live(self) -> None:
        """Start continuous updates during recording.
        
        The widget auto-scrolls to show the latest audio.
        """
        self._auto_scroll = True
        self._update_timer.start(33)  # 30fps
    
    def stop_live(self) -> None:
        """Stop updates when recording stops."""
        self._update_timer.stop()
        # Set viewport to show the full recording (or last 30s)
        if self._model:
            duration = self._model.duration
            if duration > 30.0:
                self._viewport_start = max(0.0, duration - 30.0)
                self._viewport_end = duration
            else:
                self._viewport_start = 0.0
                self._viewport_end = max(30.0, duration)
        self.update()
    
    def set_viewport(self, start: float, end: float) -> None:
        """Set the visible time range (for scroll/zoom after recording)."""
        self._viewport_start = max(0.0, start)
        self._viewport_end = max(self._viewport_start + 0.1, end)
        self._auto_scroll = False
        self.update()
    
    def set_color(self, color: str) -> None:
        """Change the waveform color."""
        self._renderer = WaveformRenderer(color=color)
        self.update()
    
    def _on_timer(self) -> None:
        """Called 30x/sec during live recording — auto-scroll + repaint.
        
        Also called during playback to update the cursor position.
        """
        if self._model and self._auto_scroll:
            duration = self._model.duration
            # Keep a 30s window, scrolling to show the latest
            if duration > 30.0:
                self._viewport_start = duration - 30.0
                self._viewport_end = duration
            else:
                self._viewport_start = 0.0
                self._viewport_end = max(30.0, duration)
        
        # Update playback cursor position during playback
        if self._is_playing and self._media_player is not None:
            try:
                pos_ms = self._media_player.position()
                self._playback_position = pos_ms / 1000.0
                # Auto-scroll if the cursor goes outside the viewport
                if self._playback_position > self._viewport_end:
                    self._viewport_end = self._playback_position + 5.0
                    self._viewport_start = self._viewport_end - 30.0
                    if self._viewport_start < 0:
                        self._viewport_start = 0.0
                        self._viewport_end = 30.0
            except Exception:
                pass
        
        self.update()
    
    def play(self) -> None:
        """Start playback of the recorded audio."""
        if not self._model or not self._model.audio_path:
            return
        if not os.path.exists(self._model.audio_path):
            return
        
        # Lazy-initialize QMediaPlayer
        if self._media_player is None:
            try:
                from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
                self._media_player = QMediaPlayer(self)
                self._audio_output = QAudioOutput(self)
                self._media_player.setAudioOutput(self._audio_output)
                self._audio_output.setVolume(1.0)
                self._media_player.positionChanged.connect(self._on_position_changed)
                self._media_player.mediaStatusChanged.connect(self._on_media_status_changed)
            except ImportError:
                # PySide6 QtMultimedia not available — playback disabled
                return
        
        # Set the audio source
        self._media_player.setSource(QUrl.fromLocalFile(self._model.audio_path))
        self._media_player.play()
        self._is_playing = True
        self._update_timer.start(33)  # 30fps cursor updates
    
    def pause(self) -> None:
        """Pause playback."""
        if self._media_player is not None:
            self._media_player.pause()
        self._is_playing = False
    
    def stop(self) -> None:
        """Stop playback and reset cursor to the beginning."""
        self._stop_playback()
        self._playback_position = 0.0
        self.update()
    
    def _stop_playback(self) -> None:
        """Internal: stop playback without resetting cursor."""
        if self._media_player is not None and self._is_playing:
            self._media_player.stop()
        self._is_playing = False
    
    def _on_position_changed(self, position: int) -> None:
        """QMediaPlayer position changed (position in milliseconds)."""
        self._playback_position = position / 1000.0
        self.update()
    
    def _on_media_status_changed(self, status) -> None:
        """QMediaPlayer media status changed — detect end of playback."""
        from PySide6.QtMultimedia import QMediaPlayer
        if status == QMediaPlayer.EndOfMedia:
            self._is_playing = False
            self.playback_finished.emit()
            self._playback_position = 0.0
            self.update()
    
    def can_play(self) -> bool:
        """Check if playback is available (model has a valid audio_path)."""
        return (
            self._model is not None
            and self._model.audio_path is not None
            and os.path.exists(self._model.audio_path)
        )
    
    @property
    def is_playing(self) -> bool:
        return self._is_playing
    
    def paintEvent(self, event) -> None:
        """Paint the waveform + markers + playback cursor."""
        if not self._model:
            return
        
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)  # crisp bars
        
        rect = self.rect()
        width = rect.width()
        height = rect.height()
        
        # Draw waveform bars
        self._renderer.render(
            painter, self._model,
            self._viewport_start, self._viewport_end,
            width, height,
        )
        
        # Draw marker overlays
        self._renderer.render_markers(
            painter, self._model,
            self._viewport_start, self._viewport_end,
            width, height,
        )
        
        # Draw playback cursor (vertical line at the current playback position)
        if self._playback_position > 0 and self._viewport_start <= self._playback_position <= self._viewport_end:
            viewport_duration = self._viewport_end - self._viewport_start
            if viewport_duration > 0:
                cursor_x = int(((self._playback_position - self._viewport_start) / viewport_duration) * width)
                # Draw a bright vertical line
                pen = QPen(QColor("#ffffff"), 2)
                painter.setPen(pen)
                painter.drawLine(cursor_x, 0, cursor_x, height)
                # Draw a small triangle at the top
                painter.setBrush(QColor("#ffffff"))
                from PySide6.QtGui import QPolygon
                from PySide6.QtCore import QPoint
                triangle = QPolygon([
                    QPoint(cursor_x - 5, 0),
                    QPoint(cursor_x + 5, 0),
                    QPoint(cursor_x, 8),
                ])
                painter.drawPolygon(triangle)
        
        # Draw time labels (top-left)
        if self._model.duration > 0:
            painter.setPen(QPen(QColor("#A0A0A0"), 1))
            font = painter.font()
            font.setPointSize(8)
            painter.setFont(font)
            time_text = f"{self._viewport_start:.0f}s"
            if self._viewport_end - self._viewport_start > 1.0:
                time_text += f" — {self._viewport_end:.0f}s"
            painter.drawText(6, 14, time_text)
            
            # Show playback position (bottom-right)
            if self._is_playing or self._playback_position > 0:
                pos_text = f"▶ {self._playback_position:.1f}s"
                painter.drawText(width - 80, height - 6, pos_text)
        
        # Draw "no audio for playback" hint if playback isn't available
        if not self.can_play() and self._model.is_final and self._model.duration > 0:
            painter.setPen(QPen(QColor("#A0A0A0"), 1))
            font = painter.font()
            font.setPointSize(8)
            painter.setFont(font)
            painter.drawText(width - 200, 14, "(no audio file for playback)")
    
    def mousePressEvent(self, event) -> None:
        """Click on the waveform to seek playback."""
        if self._model and event.button() == Qt.LeftButton:
            x = event.position().x()
            width = self.width()
            if width > 0:
                t = self._viewport_start + (x / width) * (self._viewport_end - self._viewport_start)
                self.clicked.emit(float(t))
                # Seek playback if active
                if self._media_player is not None and self.can_play():
                    self._media_player.setPosition(int(t * 1000))
                    self._playback_position = t
                    self.update()
    
    def sizeHint(self):
        from PySide6.QtCore import QSize
        return QSize(400, self._min_height)

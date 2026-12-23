"""
VibeVoice Studio — Navigation Sidebar

Refined sidebar with Lucide SVG icons (monochrome outline style).
Icons change color based on state: active (emerald), inactive (gray), hover (white).
"""
from __future__ import annotations
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QPushButton, QLabel, QButtonGroup, QFrame,
    QScrollArea, QSizePolicy, QHBoxLayout,
)

from ..icons import get_icon, get_active_icon, COLOR_INACTIVE, COLOR_ACTIVE, COLOR_HOVER

PAGES = [
    ("home",          "Home",          "home",          "Dashboard — system overview & quick actions"),
    ("transcription", "Transcription", "mic",           "Batch transcription — drag, drop, transcribe"),
    ("live",          "Live",          "radio",         "Real-time microphone transcription"),
    ("models",        "Models",        "package",       "Model manager — install, remove, verify"),
    ("downloads",     "Downloads",     "download",      "Active downloads — pause, resume, retry"),
    ("export",        "Export",        "file-output",   "Export transcripts — TXT, DOCX, SRT, JSON…"),
    ("history",       "History",       "clock",         "Past transcription jobs — search, re-open"),
    ("settings",      "Settings",      "settings",      "Application settings — theme, paths, defaults"),
    ("diagnostics",   "Diagnostics",   "stethoscope",   "System health — GPU, CUDA, dependencies"),
    ("about",         "About",         "info",          "About VibeVoice Studio"),
]

ICON_SIZE = 18


class NavButton(QPushButton):
    """Navigation button with SVG icon + label."""

    def __init__(self, key: str, label: str, icon_name: str, tooltip: str):
        super().__init__()
        self._key = key
        self._icon_name = icon_name
        self.setObjectName("navButton")
        self.setCheckable(True)
        self.setToolTip(tooltip)
        self.setMinimumHeight(40)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.setText("")  # Don't use QPushButton's built-in text

        # Layout: icon + text horizontally
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(10)

        # Icon label — fixed size, centered
        self._icon_label = QLabel()
        self._icon_label.setFixedSize(ICON_SIZE, ICON_SIZE)
        self._icon_label.setAlignment(Qt.AlignCenter)
        self._update_icon(False)
        layout.addWidget(self._icon_label, 0, Qt.AlignVCenter | Qt.AlignLeft)

        # Text label
        self._text_label = QLabel(label)
        self._text_label.setObjectName("navButtonText")
        self._text_label.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        layout.addWidget(self._text_label, 1, Qt.AlignVCenter)
        layout.addStretch()

    def _update_icon(self, active: bool):
        """Update the icon color based on active state."""
        color = COLOR_ACTIVE if active else COLOR_INACTIVE
        icon = get_icon(self._icon_name, color, ICON_SIZE)
        # Use a pixmap that exactly matches the label size
        pixmap = icon.pixmap(ICON_SIZE, ICON_SIZE)
        self._icon_label.setPixmap(pixmap)
        self._icon_label.setFixedSize(ICON_SIZE, ICON_SIZE)

    def setChecked(self, checked: bool):
        """Override to update icon color when checked state changes."""
        super().setChecked(checked)
        self._update_icon(checked)
        # Update text color via stylesheet
        if checked:
            self._text_label.setStyleSheet(f"color: {COLOR_ACTIVE}; font-weight: 600; background: transparent;")
        else:
            self._text_label.setStyleSheet(f"color: {COLOR_INACTIVE}; font-weight: 500; background: transparent;")

    @property
    def key(self) -> str:
        return self._key


class Sidebar(QWidget):
    page_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("sidebar")
        self.setFixedWidth(220)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # --- Logo ---
        logo_frame = QFrame()
        logo_frame.setObjectName("sidebarLogo")
        logo_frame.setFixedHeight(64)
        logo_layout = QVBoxLayout(logo_frame)
        logo_layout.setContentsMargins(20, 12, 20, 12)
        logo_layout.setSpacing(0)
        title = QLabel("VibeVoice")
        title.setObjectName("sidebarTitle")
        subtitle = QLabel("Speech Studio")
        subtitle.setObjectName("sidebarSubtitle")
        logo_layout.addWidget(title)
        logo_layout.addWidget(subtitle)
        layout.addWidget(logo_frame)

        # --- Nav buttons ---
        self._buttons: dict[str, NavButton] = {}
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        container = QWidget()
        nav_layout = QVBoxLayout(container)
        nav_layout.setContentsMargins(10, 12, 10, 12)
        nav_layout.setSpacing(2)

        for key, label, icon_name, tooltip in PAGES:
            btn = NavButton(key, label, icon_name, tooltip)
            btn.clicked.connect(lambda checked=False, k=key: self._on_clicked(k))
            self._group.addButton(btn)
            self._buttons[key] = btn
            nav_layout.addWidget(btn)

        nav_layout.addStretch()
        scroll.setWidget(container)
        layout.addWidget(scroll, 1)

        # --- Footer ---
        footer = QLabel("v1.0.0")
        footer.setObjectName("sidebarFooter")
        footer.setAlignment(Qt.AlignCenter)
        footer.setFixedHeight(32)
        layout.addWidget(footer)

        if self._buttons:
            self._buttons["home"].setChecked(True)

    def _on_clicked(self, key: str) -> None:
        self.page_requested.emit(key)

    def select_page(self, key: str) -> None:
        if key in self._buttons:
            self._buttons[key].setChecked(True)

    def add_keyboard_shortcuts(self, parent_widget) -> None:
        for i, (key, _, _, _) in enumerate(PAGES[:9], start=1):
            action = QAction(parent_widget)
            action.setShortcut(QKeySequence(f"Alt+{i}"))
            action.triggered.connect(lambda checked=False, k=key: self._on_clicked(k))
            parent_widget.addAction(action)

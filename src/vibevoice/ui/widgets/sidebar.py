"""
VibeVoice Studio — Navigation Sidebar

Refined sidebar with Lucide SVG icons (monochrome outline style).
Icons change color based on state: active (lavender) or not.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QPushButton, QLabel, QButtonGroup, QFrame,
    QScrollArea, QSizePolicy, QHBoxLayout,
)

from ... import __version__
from ..icons import get_icon, COLOR_INACTIVE, COLOR_ACTIVE

PAGES = [
    ("transcription", "Files", "file-output", "Turn recordings and videos into text"),
    ("live", "Live", "mic", "Speak, and read the text as you go"),
    ("history", "History", "clock", "Every finished transcript"),
    ("settings", "Settings", "settings", ""),
]

ICON_SIZE = 22


class NavButton(QPushButton):
    """Navigation button with SVG icon + label."""

    def __init__(self, key: str, label: str, icon_name: str, tooltip: str):
        super().__init__()
        self._key = key
        self._icon_name = icon_name
        self.setObjectName("navButton")
        self.setCheckable(True)
        # Also when the button group switches the previous page's button off.
        self.toggled.connect(self._show_state)
        self.setToolTip(tooltip)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.setText("")  # Don't use QPushButton's built-in text

        # Layout: icon + text horizontally
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(12)

        # Icon label — fixed size, centered
        self._icon_label = QLabel()
        self._icon_label.setFixedSize(ICON_SIZE, ICON_SIZE)
        self._icon_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._icon_label, 0, Qt.AlignVCenter | Qt.AlignLeft)

        # Text label
        self._text_label = QLabel(label)
        self._text_label.setObjectName("navButtonText")
        self._text_label.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        layout.addWidget(self._text_label, 1, Qt.AlignVCenter)
        layout.addStretch()
        self._show_state(False)

    def _update_icon(self, active: bool):
        """Update the icon color based on active state."""
        color = COLOR_ACTIVE if active else COLOR_INACTIVE
        icon = get_icon(self._icon_name, color, ICON_SIZE)
        # Use a pixmap that exactly matches the label size
        pixmap = icon.pixmap(ICON_SIZE, ICON_SIZE)
        self._icon_label.setPixmap(pixmap)
        self._icon_label.setFixedSize(ICON_SIZE, ICON_SIZE)

    def _show_state(self, checked: bool):
        self._update_icon(checked)
        # Update text color via stylesheet
        if checked:
            self._text_label.setStyleSheet(f"color: {COLOR_ACTIVE}; font-weight: 600; font-size: 15px;")
        else:
            self._text_label.setStyleSheet(f"color: {COLOR_INACTIVE}; font-weight: 400; font-size: 15px;")

    @property
    def key(self) -> str:
        return self._key


class Sidebar(QFrame):
    page_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setFixedWidth(200)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # --- Name ---
        head = QHBoxLayout()
        head.setContentsMargins(18, 20, 18, 10)
        head.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(QIcon(str(Path(__file__).parents[1] / "app.ico")).pixmap(36, 36))
        head.addWidget(logo)
        names = QVBoxLayout()
        names.setSpacing(0)
        title = QLabel("VibeVoice")
        title.setObjectName("sidebarTitle")
        subtitle = QLabel("Studio")
        subtitle.setObjectName("caption")
        names.addWidget(title)
        names.addWidget(subtitle)
        head.addLayout(names, 1)
        layout.addLayout(head)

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
        nav_layout.setContentsMargins(12, 12, 12, 12)
        nav_layout.setSpacing(6)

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
        footer = QLabel(f"v{__version__}")
        footer.setObjectName("sidebarFooter")
        footer.setAlignment(Qt.AlignCenter)
        footer.setFixedHeight(32)
        layout.addWidget(footer)

    def _on_clicked(self, key: str) -> None:
        self.page_requested.emit(key)

    def select_page(self, key: str) -> None:
        if key in self._buttons:
            self._buttons[key].setChecked(True)

    def add_keyboard_shortcuts(self, parent_widget) -> None:
        for i, (key, _, _, _) in enumerate(PAGES, start=1):
            action = QAction(parent_widget)
            action.setShortcut(QKeySequence(f"Alt+{i}"))
            action.triggered.connect(lambda checked=False, k=key: self._on_clicked(k))
            parent_widget.addAction(action)

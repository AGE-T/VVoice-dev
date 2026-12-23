"""
VibeVoice Studio — Base Page

All pages inherit from BasePage. Refined header matching the web preview UI.
"""
from __future__ import annotations
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QFrame, QHBoxLayout


class BasePage(QWidget):
    def __init__(self, ctx, title: str = "", subtitle: str = ""):
        super().__init__()
        self.ctx = ctx
        self._title = title
        self._subtitle = subtitle

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(24, 24, 24, 24)
        self._layout.setSpacing(16)

        # --- Page header ---
        if title:
            header = QFrame()
            header.setObjectName("pageHeader")
            header_layout = QVBoxLayout(header)
            header_layout.setContentsMargins(0, 0, 0, 0)
            header_layout.setSpacing(4)
            self._title_label = QLabel(title)
            self._title_label.setObjectName("pageTitle")
            header_layout.addWidget(self._title_label)
            if subtitle:
                self._subtitle_label = QLabel(subtitle)
                self._subtitle_label.setObjectName("pageSubtitle")
                header_layout.addWidget(self._subtitle_label)
            self._layout.addWidget(header)

        # --- Content area ---
        self._content_layout = QVBoxLayout()
        self._content_layout.setSpacing(16)
        self._layout.addLayout(self._content_layout, 1)

    @property
    def content_layout(self):
        return self._content_layout

    def refresh(self) -> None:
        pass

    def log(self, message: str) -> None:
        self.ctx.log(message)

    def make_section_title(self, icon: str, text: str) -> QLabel:
        """Create a small uppercase section title with an icon, like the web UI."""
        label = QLabel(f"{icon}  {text.upper()}")
        label.setObjectName("sectionTitle")
        return label

    def make_card(self) -> QFrame:
        """Create a rounded card container."""
        card = QFrame()
        card.setObjectName("card")
        return card

"""A button of the row above a transcript: the same height and icon size on every page."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QPushButton

from ..icons import get_icon

ICON, GAP = 18, 6       # the gap belongs to the picture: Qt has no setting for it


class BarButton(QPushButton):
    """`kind` is start_btn (the main action), stop_btn or bar_btn."""

    def __init__(self, text: str, icon: str, kind: str = "bar_btn"):
        super().__init__(text)
        self.setObjectName(kind)
        self.setCursor(Qt.PointingHandCursor)
        self.setIconSize(QSize(ICON + GAP, ICON))
        self.show_icon(icon)

    def show_icon(self, name: str) -> None:
        drawn = get_icon(name, "#FFFFFF", ICON).pixmap(ICON, ICON)
        icon = QIcon()
        for mode, opacity in ((QIcon.Normal, 1.0), (QIcon.Disabled, 0.4)):
            picture = QPixmap(ICON + GAP, ICON)
            picture.fill(Qt.transparent)
            p = QPainter(picture)
            p.setOpacity(opacity)
            p.drawPixmap(0, 0, drawn)
            p.end()
            icon.addPixmap(picture, mode)
        self.setIcon(icon)

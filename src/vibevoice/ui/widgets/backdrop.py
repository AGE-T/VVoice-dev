"""The dim coloured background behind the panels, as in GUINEO.

It is drawn once for each window size and does not move: the graphics card is
left to the speech models.
"""
from __future__ import annotations

from PySide6.QtGui import QColor, QImage, QPainter, QPixmap, QRadialGradient
from PySide6.QtWidgets import QWidget

BASE = QColor(6, 6, 12)
# Centre and radius as parts of the window, colour, strength
LIGHTS = [
    (0.10, 0.90, 0.60, (110, 20, 242), 0.50),    # violet
    (0.95, 0.10, 0.55, (25, 46, 230), 0.45),     # indigo
    (0.60, 1.00, 0.50, (10, 148, 235), 0.35),    # cyan
    (0.30, 0.00, 0.40, (242, 69, 13), 0.35),     # amber
    (1.00, 0.85, 0.45, (199, 20, 148), 0.40),    # magenta
]
SMALL = 480     # drawn this wide, then stretched: soft and quick


class Backdrop(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._picture = QPixmap()

    def _draw(self) -> QPixmap:
        w, h = SMALL, max(1, SMALL * self.height() // max(1, self.width()))
        image = QImage(w, h, QImage.Format_RGB32)
        image.fill(BASE)
        p = QPainter(image)
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        for x, y, radius, (r, g, b), strength in LIGHTS:
            light = QRadialGradient(x * w, y * h, radius * w)
            for at, part in ((0, 1.0), (0.35, 0.65), (0.7, 0.18), (1, 0.0)):
                light.setColorAt(at, QColor(r, g, b, int(255 * strength * part)))
            p.fillRect(image.rect(), light)
        p.end()
        return QPixmap.fromImage(image)

    def resizeEvent(self, event) -> None:
        self._picture = self._draw()
        super().resizeEvent(event)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawPixmap(self.rect(), self._picture)

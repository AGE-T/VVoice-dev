"""Draws src/vibevoice/ui/app.ico: a microphone on the violet of the application."""
import struct
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter
from PySide6.QtSvg import QSvgRenderer

UI = Path(__file__).resolve().parents[2] / "src" / "vibevoice" / "ui"


def png(size: int) -> bytes:
    svg = (UI / "icons" / "mic.svg").read_text(encoding="utf-8").replace("currentColor", "#ffffff")
    image = QImage(size, size, QImage.Format_ARGB32)
    image.fill(Qt.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.Antialiasing)
    shade = QLinearGradient(0, 0, 0, size)
    shade.setColorAt(0, QColor("#8B5CF6"))
    shade.setColorAt(1, QColor("#5B2FB8"))
    p.setBrush(shade)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.22, size * 0.22)
    edge = size * 0.17
    QSvgRenderer(QByteArray(svg.encode())).render(p, QRectF(edge, edge, size - 2 * edge, size - 2 * edge))
    p.end()
    buffer = QBuffer()
    buffer.open(QIODevice.WriteOnly)
    image.save(buffer, "PNG")
    return bytes(buffer.data())


if __name__ == "__main__":
    app = QGuiApplication([])
    sizes = (16, 20, 24, 32, 40, 48, 64, 128, 256)
    pictures = [png(s) for s in sizes]
    at = 6 + 16 * len(sizes)
    head = struct.pack("<HHH", 0, 1, len(sizes))
    for s, data in zip(sizes, pictures):
        head += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), at)
        at += len(data)
    (UI / "app.ico").write_bytes(head + b"".join(pictures))

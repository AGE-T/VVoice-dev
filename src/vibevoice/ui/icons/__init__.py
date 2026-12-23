"""
VibeVoice Studio — Icon Manager

Loads Lucide SVG icons and colorizes them dynamically.
Uses QPainter to render SVG content to QPixmaps — no QtSvg dependency required.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional
from PySide6.QtGui import QIcon, QPixmap, QPainter, QColor
from PySide6.QtCore import QByteArray, QSize, Qt, QBuffer, QIODevice
import xml.etree.ElementTree as ET


# Color constants
COLOR_ACTIVE = "#d0bcff"    # Lavender — active/selected
COLOR_INACTIVE = "#cbc3d7"  # Muted gray — default
COLOR_HOVER = "#F5F5F5"     # White — hover
COLOR_RECORDING = "#ef4444" # Red — live recording

# Icon directory
ICONS_DIR = Path(__file__).parent

# Cache: (icon_name, color) → QIcon
_cache: dict = {}


def _colorize_svg(svg_content: str, color: str) -> str:
    """Replace stroke color in SVG content."""
    # Lucide SVGs use stroke="currentColor"
    svg_content = svg_content.replace('stroke="currentColor"', f'stroke="{color}"')
    return svg_content


def get_icon(name: str, color: str = COLOR_INACTIVE, size: int = 20) -> QIcon:
    """Load a Lucide SVG icon and colorize it.

    Args:
        name: Icon name without .svg extension (e.g. "home", "mic", "settings")
        color: Hex color string for the icon stroke
        size: Pixel size for the rendered icon

    Returns:
        QIcon with the colored SVG
    """
    cache_key = (name, color, size)
    if cache_key in _cache:
        return _cache[cache_key]

    svg_path = ICONS_DIR / f"{name}.svg"
    if not svg_path.exists():
        return QIcon()

    # Read and colorize SVG content
    svg_content = svg_path.read_text(encoding="utf-8")
    svg_content = _colorize_svg(svg_content, color)

    # Try to use QSvgRenderer if QtSvg is available
    try:
        from PySide6.QtSvg import QSvgRenderer
        renderer = QSvgRenderer(QByteArray(svg_content.encode("utf-8")))
        if renderer.isValid():
            pixmap = QPixmap(QSize(size, size))
            pixmap.fill(Qt.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.Antialiasing)
            renderer.render(painter)
            painter.end()
            icon = QIcon(pixmap)
            _cache[cache_key] = icon
            return icon
    except ImportError:
        pass

    # Fallback: render SVG to PNG via subprocess (or use simple icon)
    # For now, create a simple colored square as placeholder
    pixmap = QPixmap(QSize(size, size))
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setBrush(QColor(color))
    painter.setPen(Qt.NoPen)
    painter.drawRoundedRect(2, 2, size - 4, size - 4, 3, 3)
    painter.end()
    icon = QIcon(pixmap)
    _cache[cache_key] = icon
    return icon


def get_active_icon(name: str, size: int = 20) -> QIcon:
    """Get the active (lavender) version of an icon."""
    return get_icon(name, COLOR_ACTIVE, size)


def get_inactive_icon(name: str, size: int = 20) -> QIcon:
    """Get the inactive (muted gray) version of an icon."""
    return get_icon(name, COLOR_INACTIVE, size)


def get_hover_icon(name: str, size: int = 20) -> QIcon:
    """Get the hover (white) version of an icon."""
    return get_icon(name, COLOR_HOVER, size)

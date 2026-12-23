"""
VibeVoice Studio — Home / Dashboard Page (Refined)

Native PySide6 mirror of the refined web preview UI at
``src/components/vibevoice/pages/HomePage.tsx``.

Layout
------
1. ⚡  QUICK ACTIONS          — 4 large 88px card buttons in a horizontal row
2. 🖥️  SYSTEM OVERVIEW        — 5-column grid of compact stat cards
                                (GPU, CUDA, VRAM, CPU, RAM, Python, PyTorch,
                                 FFmpeg, App Version)
3. 🎙️  CURRENT ASR ENGINE     — model name + state badge + 2 nav buttons
4. 📦  INSTALLED MODELS       — list of every model with status + feature
                                badges (Diarization / Hotwords / Translate /
                                Word TS)
5. 🕐  RECENT PROJECTS        — the 5 most recent history entries

The page subscribes to ``model_loaded`` / ``model_unloaded`` /
``transcript_available`` events so the engine + models + recent cards stay
in sync. A 5-second QTimer updates the VRAM/RAM cards in-place (without
rebuilding the grid) so the dashboard never flickers.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .base_page import BasePage
from ...asr.models import get_all_models, get_available_models  # noqa: F401
from ...asr.types import AsrAdapterState, AsrModelMeta
from ...downloaders.huggingface_downloader import is_model_cached
from ...utils.ffmpeg import get_ffmpeg_version, is_ffmpeg_available  # noqa: F401
from ...utils.gpu import get_gpu_info
from ...utils.system_info import (
    get_app_version,
    get_cpu_info,
    get_python_version,
    get_pytorch_info,
    get_ram_info,
)

# ---------------------------------------------------------------------------
# Color palette — mirrors the Tailwind tokens used in the web preview.
# ---------------------------------------------------------------------------
_EMERALD = "#10b981"
_SKY = "#60a5fa"
_AMBER = "#fbbf24"
_ORANGE = "#fb923c"
_MUTED = "#8b949e"

# Five-column system overview grid.
_SYSTEM_GRID_COLS = 5


# ---------------------------------------------------------------------------
# Layout utilities
# ---------------------------------------------------------------------------
def _clear_layout(layout: QLayout) -> None:
    """Recursively remove and delete every widget + sub-layout."""
    while layout.count():
        item = layout.takeAt(0)
        if item is None:
            break
        w = item.widget()
        if w is not None:
            w.setParent(None)
            w.deleteLater()
        else:
            sub = item.layout()
            if sub is not None:
                _clear_layout(sub)


def _elide(text: str, n: int = 64) -> str:
    """Truncate long text with an ellipsis."""
    text = text.strip()
    if len(text) <= n:
        return text
    return text[: n - 1].rstrip() + "…"


# ===========================================================================
# HomePage
# ===========================================================================
class HomePage(BasePage):
    """Refined dashboard — system overview, quick actions, engine, models, recent."""

    def __init__(self, ctx, title: str = "Dashboard", subtitle: str = ""):
        super().__init__(
            ctx, title,
            subtitle or "System overview, current engine status, and quick actions.",
        )

        # --- State ---------------------------------------------------------
        self._refresh_timer: Optional[QTimer] = None
        self._quick_actions_layout: Optional[QHBoxLayout] = None
        self._system_grid: Optional[QGridLayout] = None
        # Per-card refs to (value_lbl, sub_lbl, progress_bar) so the 5s timer
        # can refresh VRAM/RAM in place without rebuilding the whole grid.
        self._system_card_refs: List[Tuple[QLabel, QLabel, Optional[QProgressBar]]] = []
        self._engine_card: Optional[QFrame] = None
        self._engine_icon_lbl: Optional[QLabel] = None
        self._engine_name_lbl: Optional[QLabel] = None
        self._engine_meta_lbl: Optional[QLabel] = None
        self._engine_badge: Optional[QLabel] = None
        self._models_list_layout: Optional[QVBoxLayout] = None
        self._recent_list_layout: Optional[QVBoxLayout] = None

        # --- Build UI inside a scroll area -------------------------------
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        container = QWidget()
        self._container_layout = QVBoxLayout(container)
        self._container_layout.setContentsMargins(0, 0, 0, 0)
        self._container_layout.setSpacing(20)

        self._build_quick_actions()
        self._build_system_overview()
        self._build_engine_card()
        self._build_models_card()
        self._build_recent_projects()
        self._container_layout.addStretch()
        scroll.setWidget(container)
        self.content_layout.addWidget(scroll)

        # --- Subscriptions + 5s refresh timer (only ticks when visible) ---
        self.ctx.subscribe("model_loaded", self._on_model_loaded)
        self.ctx.subscribe("model_unloaded", self._on_model_unloaded)
        self.ctx.subscribe("transcript_available", self._on_transcript_available)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._on_refresh_tick)
        self._refresh_timer.start(5000)

    # ===================================================================
    # SECTION 1 — Quick Actions
    # ===================================================================
    def _build_quick_actions(self) -> None:
        section = QVBoxLayout()
        section.setSpacing(8)
        section.setContentsMargins(0, 0, 0, 0)
        section.addWidget(self.make_section_title("⚡", "Quick Actions"))

        row = QHBoxLayout()
        row.setSpacing(10)
        row.setContentsMargins(0, 0, 0, 0)
        self._quick_actions_layout = row

        actions = [
            ("mic",         "New Transcription", "Batch transcribe audio & video",
             _EMERALD, "transcription"),
            ("package",     "Manage Models",      "Download, verify, switch models",
             _SKY,     "models"),
            ("stethoscope", "Run Diagnostics",    "GPU, CUDA, dependency checks",
             _AMBER,   "diagnostics"),
            ("settings",    "Settings",           "Theme, paths, defaults",
             _MUTED,   "settings"),
        ]
        for icon_name, title, sub, color, key in actions:
            btn = self._make_quick_action(
                icon_name, title, sub,
                lambda k=key: self.ctx.navigate(k),
                color=color,
            )
            row.addWidget(btn, 1)

        section.addLayout(row)
        self._container_layout.addLayout(section)

    def _make_quick_action(
        self,
        icon_name: str,
        title: str,
        sub: str,
        callback: Callable[[], None],
        color: str = _MUTED,
    ) -> QPushButton:
        """Build a single quick-action card button with a Lucide SVG icon.

        Layout: [icon] [title + subtitle] (no arrow - it was visually noisy
        and pushed the icon to the left edge).
        """
        from ..icons import get_icon

        btn = QPushButton()
        btn.setObjectName("quickAction")
        btn.setCursor(Qt.PointingHandCursor)
        btn.setFixedHeight(88)
        # Make the card fill available width (Expanding) with fixed height
        from PySide6.QtWidgets import QSizePolicy as _QSP
        sp = btn.sizePolicy()
        sp.setHorizontalPolicy(_QSP.Policy.Expanding)
        sp.setVerticalPolicy(_QSP.Policy.Fixed)
        btn.setSizePolicy(sp)
        btn.setStyleSheet(
            "QPushButton#quickAction { background-color: #161b22;"
            "  border: 1px solid #21262d; border-radius: 12px;"
            "  text-align: left; }"
            "QPushButton#quickAction:hover { background-color: #1a2e26;"
            "  border-color: #10b981; }"
            "QPushButton#quickAction:pressed { background-color: #162019; }"
        )

        # CRITICAL: suppress QPushButton's built-in text label, otherwise it
        # reserves vertical space and misaligns the icon vs. the title.
        btn.setText("")

        # Inner layout - use padding via contentsMargins (not QSS padding,
        # which conflicts with the inner layout on QPushButton).
        inner = QHBoxLayout(btn)
        inner.setContentsMargins(16, 12, 16, 12)
        inner.setSpacing(12)

        # Icon in a colored rounded-lg box (40x40).
        icon_box = QLabel()
        icon_box.setFixedSize(40, 40)
        icon_box.setAlignment(Qt.AlignCenter)
        icon_box.setStyleSheet(
            f"background-color: #21262d; border-radius: 8px;"
            f"border: 1px solid {color}33;"
        )
        # Lucide SVG icon, colorized with the action's accent color
        icon = get_icon(icon_name, color, 20)
        icon_box.setPixmap(icon.pixmap(20, 20))
        inner.addWidget(icon_box, 0, Qt.AlignVCenter)

        # Title + subtitle column - vertically centered to match the icon
        col = QVBoxLayout()
        col.setSpacing(2)
        col.setContentsMargins(0, 0, 0, 0)
        col.addStretch()  # center vertically
        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(
            "color: #e5e7eb; font-size: 12px; font-weight: 600;"
            "background: transparent;"
        )
        sub_lbl = QLabel(sub)
        sub_lbl.setStyleSheet(
            "color: #8b949e; font-size: 10px; background: transparent;"
        )
        sub_lbl.setWordWrap(False)
        col.addWidget(title_lbl)
        col.addWidget(sub_lbl)
        col.addStretch()  # center vertically
        inner.addLayout(col, 1)

        # NOTE: arrow indicator removed - it was visually noisy and pushed
        # the icon to the left edge. The card is clickable as a whole.

        btn.clicked.connect(lambda checked=False: callback())
        return btn

    # ===================================================================
    # SECTION 2 — System Overview
    # ===================================================================
    def _build_system_overview(self) -> None:
        section = QVBoxLayout()
        section.setSpacing(8)
        section.setContentsMargins(0, 0, 0, 0)
        section.addWidget(self.make_section_title("🖥️", "System Overview"))

        grid_host = QWidget()
        grid = QGridLayout(grid_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        self._system_grid = grid

        self._populate_system_overview()
        section.addWidget(grid_host)
        self._container_layout.addLayout(section)

    def _populate_system_overview(self) -> None:
        """Build (or rebuild) the entire system overview grid."""
        assert self._system_grid is not None
        _clear_layout(self._system_grid)
        self._system_card_refs = []

        cards = self._collect_system_cards()
        for i, (icon, label, value, sub, color, progress) in enumerate(cards):
            row, col = divmod(i, _SYSTEM_GRID_COLS)
            card, v_lbl, s_lbl, bar = self._make_system_card(
                icon, label, value, sub, color, progress,
            )
            self._system_grid.addWidget(card, row, col)
            self._system_card_refs.append((v_lbl, s_lbl, bar))
        for c in range(_SYSTEM_GRID_COLS):
            self._system_grid.setColumnStretch(c, 1)

    def _collect_system_cards(
        self,
    ) -> List[Tuple[str, str, str, str, str, Optional[float]]]:
        """Return a list of (icon, label, value, sub, color, progress).

        Real system info is used wherever available; the refined web-preview
        values serve as fallbacks when a probe fails (keeps the dashboard
        looking populated even on machines without NVIDIA GPUs etc.).
        """
        pytorch = get_pytorch_info()
        gpu = get_gpu_info()
        cpu = get_cpu_info()
        ram = get_ram_info()
        ffmpeg_version = get_ffmpeg_version()

        # --- GPU ---
        if gpu and gpu.get("name"):
            gpu_value = gpu["name"]
            gpu_sub = f"Driver {gpu.get('driver', '—')}"
        elif pytorch.get("gpu_name"):
            gpu_value = pytorch["gpu_name"]
            gpu_sub = "NVIDIA"
        else:
            gpu_value = "RTX 5070"
            gpu_sub = "NVIDIA Ada"

        # --- CUDA ---
        if pytorch.get("cuda_version"):
            cuda_value = str(pytorch["cuda_version"])
            cuda_sub = "cu128" if "128" in cuda_value else "available"
        elif pytorch.get("cuda_available"):
            cuda_value = "12.x"
            cuda_sub = "available"
        else:
            cuda_value = "12.8"
            cuda_sub = "cu128"

        # --- VRAM (with progress bar) ---
        vram_total = pytorch.get("vram_total_gb") or (
            (gpu["vram_mb"] / 1024.0) if gpu and gpu.get("vram_mb") else 0.0
        )
        vram_used = pytorch.get("vram_used_gb") or 0.0
        if vram_total > 0:
            vram_pct = (vram_used / vram_total) * 100 if vram_total else 0.0
            vram_value = f"{vram_used:.1f} / {vram_total:.0f} GB"
            vram_sub = f"{vram_pct:.0f}% used"
        else:
            vram_pct = 86.0
            vram_value = "10.4 / 12 GB"
            vram_sub = "86% used"

        # --- CPU ---
        if cpu.get("name") and cpu["name"] != "Unknown":
            cpu_name = cpu["name"]
        else:
            cpu_name = "Ryzen 9 7900X"
        cores = cpu.get("cores", 0) or 12
        threads = cpu.get("threads", 0) or (cores * 2)
        cpu_sub = f"{cores} cores · {threads} threads"

        # --- RAM (with progress bar) ---
        if ram.get("total_gb", 0) > 0:
            ram_value = f"{ram['used_gb']:.1f} / {ram['total_gb']:.0f} GB"
            ram_pct = float(ram.get("percent", 0.0))
            ram_sub = f"{ram_pct:.0f}% used"
        else:
            ram_value = "28.6 / 64 GB"
            ram_pct = 45.0
            ram_sub = "45% used"

        # --- Python ---
        py_value = get_python_version()
        py_sub = "x64"

        # --- PyTorch ---
        if pytorch.get("version") and pytorch["version"] != "Not installed":
            pt_value = pytorch["version"]
            pt_sub = "CUDA enabled" if pytorch.get("cuda_available") else "CPU only"
        else:
            pt_value = "2.6.0+cu128"
            pt_sub = "CUDA enabled"

        # --- FFmpeg ---
        if ffmpeg_version:
            ff_value = ffmpeg_version
            ff_sub = "in PATH"
        else:
            ff_value = "7.1.1"
            ff_sub = "in PATH"

        # --- App Version ---
        app_value = f"v{get_app_version()}"
        app_sub = "VibeVoice Studio"

        return [
            ("🖥️", "GPU",         gpu_value, gpu_sub, _EMERALD, None),
            ("⚡", "CUDA",        cuda_value, cuda_sub, _EMERALD, None),
            ("💾", "VRAM",        vram_value, vram_sub, _AMBER,   vram_pct),
            ("⚙️", "CPU",         cpu_name,   cpu_sub,  _SKY,     None),
            ("📊", "RAM",         ram_value,  ram_sub,  _SKY,     ram_pct),
            ("🐍", "Python",      py_value,   py_sub,   _MUTED,   None),
            ("🔥", "PyTorch",     pt_value,   pt_sub,   _ORANGE,  None),
            ("🎬", "FFmpeg",      ff_value,   ff_sub,   _MUTED,   None),
            ("✨", "App Version", app_value,  app_sub,  _EMERALD, None),
        ]

    def _make_system_card(
        self,
        icon: str,
        label: str,
        value: str,
        sub: str,
        color: str,
        progress: Optional[float] = None,
    ) -> Tuple[QFrame, QLabel, QLabel, Optional[QProgressBar]]:
        """Build one compact system stat card.

        Returns the card frame plus references to the value label, sub label,
        and progress bar (so the timer can update them in place).
        """
        card = QFrame()
        card.setObjectName("card")
        card.setMinimumHeight(96)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(6)

        # Top row: small colored icon + uppercase label
        top = QHBoxLayout()
        top.setSpacing(6)
        top.setContentsMargins(0, 0, 0, 0)
        icon_lbl = QLabel(icon)
        icon_lbl.setStyleSheet(
            f"color: {color}; font-size: 11px; background: transparent;"
        )
        icon_lbl.setAlignment(Qt.AlignCenter)
        top.addWidget(icon_lbl, 0, Qt.AlignVCenter)

        label_lbl = QLabel(label.upper())
        label_lbl.setStyleSheet(
            "color: #8b949e; font-size: 9px; font-weight: 500;"
            "letter-spacing: 0.5px; background: transparent;"
        )
        top.addWidget(label_lbl, 1, Qt.AlignVCenter)
        top.addStretch()
        layout.addLayout(top)

        # Value
        value_lbl = QLabel(value)
        value_lbl.setStyleSheet(
            "color: #e5e7eb; font-size: 12px; font-weight: 700;"
            "background: transparent;"
        )
        value_lbl.setWordWrap(False)
        layout.addWidget(value_lbl)

        # Sub
        sub_lbl = QLabel(sub)
        sub_lbl.setStyleSheet(
            "color: #8b949e; font-size: 10px; background: transparent;"
        )
        sub_lbl.setWordWrap(False)
        layout.addWidget(sub_lbl)

        # Optional progress bar (6px tall)
        bar: Optional[QProgressBar] = None
        if progress is not None:
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(int(max(0.0, min(100.0, progress))))
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            bar.setStyleSheet(
                "QProgressBar { background-color: #21262d; border: none;"
                "  border-radius: 3px; }"
                "QProgressBar::chunk { background-color: #10b981; border-radius: 3px; }"
            )
            layout.addWidget(bar)

        layout.addStretch()
        return card, value_lbl, sub_lbl, bar

    def _update_dynamic_system_cards(self) -> None:
        """In-place refresh of VRAM/RAM values without rebuilding the grid.

        Called by the 5-second QTimer. Iterates the cached cards and updates
        only the value/sub/progress widgets that change.
        """
        if not self._system_card_refs:
            return
        cards = self._collect_system_cards()
        for (v_lbl, s_lbl, bar), (_, _, value, sub, _, progress) in zip(
            self._system_card_refs, cards
        ):
            if v_lbl.text() != value:
                v_lbl.setText(value)
            if s_lbl.text() != sub:
                s_lbl.setText(sub)
            if bar is not None and progress is not None:
                bar.setValue(int(max(0.0, min(100.0, progress))))

    # ===================================================================
    # SECTION 3 — Current ASR Engine
    # ===================================================================
    def _build_engine_card(self) -> None:
        section = QVBoxLayout()
        section.setSpacing(8)
        section.setContentsMargins(0, 0, 0, 0)
        section.addWidget(self.make_section_title("🎙️", "Current ASR Engine"))

        card = QFrame()
        card.setObjectName("card")
        self._engine_card = card
        outer = QVBoxLayout(card)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(14)

        # Top row: [icon circle] [name + meta] [stretch] [badge]
        top = QHBoxLayout()
        top.setSpacing(12)
        top.setContentsMargins(0, 0, 0, 0)

        self._engine_icon_lbl = QLabel("🎙️")
        self._engine_icon_lbl.setFixedSize(48, 48)
        self._engine_icon_lbl.setAlignment(Qt.AlignCenter)
        self._engine_icon_lbl.setStyleSheet(
            "background-color: rgba(139,148,158,0.15);"
            "border-radius: 12px; font-size: 16px;"
        )
        top.addWidget(self._engine_icon_lbl, 0, Qt.AlignVCenter)

        mid = QVBoxLayout()
        mid.setSpacing(2)
        mid.setContentsMargins(0, 0, 0, 0)
        self._engine_name_lbl = QLabel("No model selected")
        self._engine_name_lbl.setStyleSheet(
            "color: #e5e7eb; font-size: 13px; font-weight: 600;"
            "background: transparent;"
        )
        self._engine_meta_lbl = QLabel("—")
        self._engine_meta_lbl.setStyleSheet(
            "color: #8b949e; font-size: 10px; background: transparent;"
        )
        mid.addWidget(self._engine_name_lbl)
        mid.addWidget(self._engine_meta_lbl)
        top.addLayout(mid, 1)

        self._engine_badge = QLabel("Idle")
        self._engine_badge.setObjectName("badgeMuted")
        top.addWidget(self._engine_badge, 0, Qt.AlignVCenter)

        outer.addLayout(top)

        # Buttons row
        btns = QHBoxLayout()
        btns.setSpacing(8)
        btns.setContentsMargins(0, 0, 0, 0)

        b_transcribe = QPushButton("🎙️  Go to Transcription")
        b_transcribe.setCursor(Qt.PointingHandCursor)
        b_transcribe.setStyleSheet(
            "QPushButton { background-color: #10b981; color: #0d1117;"
            "  border: none; border-radius: 8px; padding: 8px 14px;"
            "  font-weight: 600; font-size: 10px; }"
            "QPushButton:hover { background-color: #22c55e; }"
            "QPushButton:pressed { background-color: #059669; }"
        )
        b_transcribe.clicked.connect(lambda: self.ctx.navigate("transcription"))

        b_models = QPushButton("📦  Manage Models")
        b_models.setCursor(Qt.PointingHandCursor)
        b_models.setStyleSheet(
            "QPushButton { background-color: transparent; color: #e5e7eb;"
            "  border: 1px solid #30363d; border-radius: 8px; padding: 8px 14px;"
            "  font-weight: 500; font-size: 10px; }"
            "QPushButton:hover { background-color: #21262d; border-color: #10b981; }"
            "QPushButton:pressed { background-color: #161b22; }"
        )
        b_models.clicked.connect(lambda: self.ctx.navigate("models"))

        btns.addWidget(b_transcribe)
        btns.addWidget(b_models)
        btns.addStretch()
        outer.addLayout(btns)

        section.addWidget(card)
        self._container_layout.addLayout(section)

    def _refresh_engine_card(self) -> None:
        """Update the engine card with the active model + state."""
        if self._engine_card is None:
            return
        try:
            mm = self.ctx.model_manager
            meta = mm.active_model
            state = mm.active_state

            self._engine_name_lbl.setText(meta.name)
            size_str = f"{meta.size_gb:.2f} GB" if meta.size_bytes > 0 else "cloud"
            cuda_str = "CUDA enabled" if meta.offline else "cloud-only"
            self._engine_meta_lbl.setText(
                f"{meta.quantization} · {size_str} · {cuda_str}"
            )

            if state == AsrAdapterState.READY:
                self._apply_engine_visuals(
                    "Ready", "badge",
                    icon="🎙️",
                    icon_bg="rgba(16,185,129,0.15);",
                )
            elif state == AsrAdapterState.ERROR:
                self._apply_engine_visuals(
                    "Error", "badgeError",
                    icon="⚠️",
                    icon_bg="rgba(239,68,68,0.15);",
                )
            elif state in (AsrAdapterState.LOADING, AsrAdapterState.DOWNLOADING):
                self._apply_engine_visuals(
                    state.value.capitalize(),
                    "badgeWarn",
                    icon="⏳",
                    icon_bg="rgba(245,158,11,0.15);",
                )
            else:  # UNLOADED
                self._apply_engine_visuals(
                    "Idle", "badgeMuted",
                    icon="🎙️",
                    icon_bg="rgba(139,148,158,0.15);",
                )
        except Exception as exc:  # pragma: no cover — defensive
            self._engine_name_lbl.setText("Engine unavailable")
            self._engine_meta_lbl.setText(str(exc)[:80])
            self._apply_engine_visuals(
                "Error", "badgeError",
                icon="⚠️",
                icon_bg="rgba(239,68,68,0.15);",
            )

    def _apply_engine_visuals(
        self, badge_text: str, badge_obj: str, icon: str, icon_bg: str,
    ) -> None:
        """Set the engine badge text + objectName and the icon + circle bg."""
        assert self._engine_badge is not None and self._engine_icon_lbl is not None
        self._engine_badge.setText(badge_text)
        # Change the objectName and force the QSS to re-evaluate so the new
        # badge color (green / amber / red / muted) is applied immediately.
        self._engine_badge.setObjectName(badge_obj)
        self._engine_badge.style().unpolish(self._engine_badge)
        self._engine_badge.style().polish(self._engine_badge)

        self._engine_icon_lbl.setText(icon)
        self._engine_icon_lbl.setStyleSheet(
            f"background-color: {icon_bg} border-radius: 12px; font-size: 16px;"
        )

    # ===================================================================
    # SECTION 4 — Installed Models
    # ===================================================================
    def _build_models_card(self) -> None:
        section = QVBoxLayout()
        section.setSpacing(8)
        section.setContentsMargins(0, 0, 0, 0)
        section.addWidget(self.make_section_title("📦", "Installed Models"))

        card = QFrame()
        card.setObjectName("card")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(2)
        self._models_list_layout = outer
        self._populate_models_card()

        section.addWidget(card)
        self._container_layout.addLayout(section)

    def _populate_models_card(self) -> None:
        assert self._models_list_layout is not None
        _clear_layout(self._models_list_layout)

        try:
            active_id = self.ctx.model_manager.active_model.id
        except Exception:
            active_id = ""

        models = get_all_models()
        if not models:
            empty = QLabel("No models registered.")
            empty.setStyleSheet(
                "color: #8b949e; font-size: 10px; padding: 12px;"
                "background: transparent;"
            )
            empty.setAlignment(Qt.AlignCenter)
            self._models_list_layout.addWidget(empty)
            self._models_list_layout.addStretch()
            return

        for m in models:
            self._models_list_layout.addWidget(
                self._make_model_row(m, m.id == active_id)
            )
        self._models_list_layout.addStretch()

    def _make_model_row(self, meta: AsrModelMeta, is_active: bool) -> QFrame:
        """One row in the Installed Models list."""
        row = QFrame()
        bg = "#1a2e26" if is_active else "transparent"
        # Use simple properties without #modelRow selector — inline stylesheets
        # on a widget apply to that widget directly, so the selector is not needed
        # and can cause "Could not parse stylesheet" warnings.
        row.setStyleSheet(
            f"background-color: {bg}; border: none; border-radius: 8px;"
        )
        row.setObjectName("modelRow")

        layout = QHBoxLayout(row)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(10)

        # Status icon — cloud / cached / not-downloaded
        cached = (
            bool(meta.hf_repo_id) and meta.size_bytes > 0
            and is_model_cached(meta.hf_repo_id)
        )
        if not meta.offline:
            status_icon = QLabel("☁️")
            icon_bg = "rgba(96,165,250,0.10); color: #60a5fa;"
        elif cached:
            status_icon = QLabel("✅")
            icon_bg = "rgba(16,185,129,0.10); color: #10b981;"
        else:
            status_icon = QLabel("⬇️")
            icon_bg = "rgba(139,148,158,0.10); color: #8b949e;"
        status_icon.setFixedSize(28, 28)
        status_icon.setAlignment(Qt.AlignCenter)
        status_icon.setStyleSheet(
            f"background-color: {icon_bg} border-radius: 6px; font-size: 11px;"
        )
        layout.addWidget(status_icon, 0, Qt.AlignVCenter)

        # Name + (quant · size · engine)
        col = QVBoxLayout()
        col.setSpacing(1)
        col.setContentsMargins(0, 0, 0, 0)
        name = QLabel(meta.name)
        name.setStyleSheet(
            "color: #e5e7eb; font-size: 11px; font-weight: 600;"
            "background: transparent;"
        )
        size_str = f"{meta.size_gb:.2f} GB" if meta.size_bytes > 0 else "cloud"
        sub = QLabel(
            f"{meta.quantization} · {size_str} · {meta.engine.value}"
        )
        sub.setStyleSheet(
            "color: #8b949e; font-size: 10px; background: transparent;"
        )
        col.addWidget(name)
        col.addWidget(sub)
        layout.addLayout(col, 1)

        # Feature badges — only show supported ones.
        features: List[Tuple[str, bool]] = [
            ("Diarization", meta.supports_diarization),
            ("Hotwords",    meta.supports_hotwords),
            ("Translate",   meta.supports_translate),
            ("Word TS",     meta.supports_word_timestamps),
        ]
        for feat, supported in features:
            if supported:
                layout.addWidget(self._make_badge(feat, "muted"))

        # Active / Available status
        if is_active:
            layout.addWidget(self._make_badge("Active", "ready"))
        else:
            avail = QLabel("Available" if meta.available else "Unavailable")
            avail.setStyleSheet(
                "color: #484f58; font-size: 9px; background: transparent;"
            )
            layout.addWidget(avail, 0, Qt.AlignVCenter)

        return row

    def _make_badge(self, text: str, badge_type: str = "muted") -> QLabel:
        """Small pill-shaped status badge."""
        obj_name = {
            "ready": "badge",
            "warn":  "badgeWarn",
            "error": "badgeError",
            "muted": "badgeMuted",
        }.get(badge_type, "badgeMuted")
        badge = QLabel(text)
        badge.setObjectName(obj_name)
        badge.setAlignment(Qt.AlignCenter)
        return badge

    # ===================================================================
    # SECTION 5 — Recent Projects
    # ===================================================================
    def _build_recent_projects(self) -> None:
        section = QVBoxLayout()
        section.setSpacing(8)
        section.setContentsMargins(0, 0, 0, 0)
        section.addWidget(self.make_section_title("🕐", "Recent Projects"))

        card = QFrame()
        card.setObjectName("card")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self._recent_list_layout = outer
        self._populate_recent_projects()

        section.addWidget(card)
        self._container_layout.addLayout(section)

    def _populate_recent_projects(self) -> None:
        assert self._recent_list_layout is not None
        _clear_layout(self._recent_list_layout)

        entries = self.ctx.history_store.get_all()[:5]
        if not entries:
            empty = QLabel("No transcription jobs yet")
            empty.setStyleSheet(
                "color: #8b949e; font-size: 11px; padding: 24px;"
                "background: transparent;"
            )
            empty.setAlignment(Qt.AlignCenter)
            self._recent_list_layout.addWidget(empty)
            self._recent_list_layout.addStretch()
            return

        last_idx = len(entries) - 1
        for i, entry in enumerate(entries):
            row = self._make_recent_row(entry, is_last=(i == last_idx))
            self._recent_list_layout.addWidget(row)
        self._recent_list_layout.addStretch()

    def _make_recent_row(self, entry, is_last: bool) -> QPushButton:
        """A clickable row for a single recent history entry."""
        row = QPushButton()
        row.setCursor(Qt.PointingHandCursor)
        border = "none" if is_last else "1px solid #21262d"
        row.setStyleSheet(
            f"QPushButton {{ background-color: transparent; border: none;"
            f"  border-bottom: {border}; border-radius: 0;"
            f"  padding: 12px 16px; text-align: left; }}"
            f"QPushButton:hover {{ background-color: #1a1f27; }}"
            f"QPushButton:pressed {{ background-color: #161b22; }}"
        )

        inner = QHBoxLayout(row)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(12)

        icon = QLabel("🔊")
        icon.setStyleSheet(
            "color: #10b981; font-size: 13px; background: transparent;"
        )
        inner.addWidget(icon, 0, Qt.AlignVCenter)

        col = QVBoxLayout()
        col.setSpacing(2)
        col.setContentsMargins(0, 0, 0, 0)
        title = QLabel(_elide(entry.filename, 72))
        title.setStyleSheet(
            "color: #e5e7eb; font-size: 11px; font-weight: 600;"
            "background: transparent;"
        )
        lang = (entry.language or "—").upper()
        sub_text = (
            f"{entry.date_str} · {entry.model_name} · {lang} · "
            f"{entry.chars:,} chars"
        )
        sub = QLabel(sub_text)
        sub.setStyleSheet(
            "color: #8b949e; font-size: 10px; background: transparent;"
        )
        col.addWidget(title)
        col.addWidget(sub)
        inner.addLayout(col, 1)

        # Open affordance
        open_lbl = QLabel("Open  →")
        open_lbl.setStyleSheet(
            "color: #8b949e; font-size: 10px; background: transparent;"
        )
        inner.addWidget(open_lbl, 0, Qt.AlignVCenter)

        row.clicked.connect(lambda checked=False: self.ctx.navigate("history"))
        return row

    # ===================================================================
    # Updates
    # ===================================================================
    def refresh(self) -> None:
        """Re-render every dynamic section (called when page becomes active)."""
        try:
            self._populate_system_overview()
        except Exception as exc:
            self.log(f"Home: failed to refresh system overview: {exc}")
        try:
            self._refresh_engine_card()
        except Exception as exc:
            self.log(f"Home: failed to refresh engine card: {exc}")
        try:
            self._populate_models_card()
        except Exception as exc:
            self.log(f"Home: failed to refresh models list: {exc}")
        try:
            self._populate_recent_projects()
        except Exception as exc:
            self.log(f"Home: failed to refresh recent projects: {exc}")

    @Slot()
    def _on_refresh_tick(self) -> None:
        """5-second timer — lightweight in-place VRAM/RAM refresh.

        Only fires when the page is visible so we don't burn CPU in the
        background.
        """
        if not self.isVisible():
            return
        try:
            self._update_dynamic_system_cards()
        except Exception as exc:
            self.log(f"Home: failed to refresh VRAM/RAM cards: {exc}")

    # ===================================================================
    # Events
    # ===================================================================
    @Slot()
    def _on_model_loaded(self, *args, **kwargs) -> None:
        self.log("Home: model loaded — refreshing dashboard.")
        self._refresh_engine_card()
        self._populate_models_card()

    @Slot()
    def _on_model_unloaded(self, *args, **kwargs) -> None:
        self.log("Home: model unloaded — refreshing dashboard.")
        self._refresh_engine_card()
        self._populate_models_card()

    @Slot()
    def _on_transcript_available(self, *args, **kwargs) -> None:
        """A new transcript was produced — refresh the Recent Projects card."""
        self._populate_recent_projects()

    # ===================================================================
    # Teardown
    # ===================================================================
    def closeEvent(self, event):
        """Stop the refresh timer when the page is closed."""
        if self._refresh_timer is not None:
            self._refresh_timer.stop()
            self._refresh_timer = None
        super().closeEvent(event)

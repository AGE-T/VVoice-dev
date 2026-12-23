"""
VibeVoice Studio — Transcription Page

The main batch-transcription studio. There is exactly ONE transcription mode:

  • Whisper + Diarization — VAD → faster-whisper CT2 → Pyannote 3.1
    Best accuracy, word-level speaker assignment, needs HF token.

(The legacy "Whisper Only" and "MOSS End-to-End" modes were removed in V2.1.
whisper_only was just faster-whisper without diarization, which the Whisper +
Diarization mode already covers. MOSS was removed because it caused sampling
crashes and adapter issues. EnginePool still accepts the legacy "whisper_only"
and "moss_e2e" keys as deprecated backwards-compat aliases that normalize to
Faster-Whisper, so any old saved `transcription_mode` value still works.)

UI:
  • Mode selector (single card showing the Whisper + Diarization pipeline)
  • Drop zone (drag & drop + click-to-browse + folder browse)
  • File queue (QListWidget with status icons ⏳🔄✅❌, Remove/Clear)
  • Common options: language combo + hotwords
  • Whisper Advanced Options panel (always shown)
  • Action bar: Start Transcription, Cancel, progress, elapsed time
  • Results: QTabWidget (Transcript / Segments / Speakers / Statistics) +
    quick export buttons
  • Background QThread worker (PipelineWorker) runs the pipeline
  • Video files are piped through FFmpeg first
  • HistoryEntry is added after every successful file
  • Whisper advanced options persist across sessions via settings_store
  • Selected mode persists across sessions via settings_store
"""

from __future__ import annotations

import os
import re
import time
import uuid
from typing import Optional

from PySide6.QtCore import (
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QBrush, QColor, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .base_page import BasePage
from .pipeline_worker import PipelineWorker
from ...store.history import HistoryEntry
from ...utils.ffmpeg import (
    ALL_SUPPORTED_FORMATS,
    is_supported_file,
)


# --------------------------------------------------------------------------
# Mode definitions — each mode maps to a fixed set of pipeline engines.
# --------------------------------------------------------------------------

MODE_DEFINITIONS: list[dict] = [
    {
        "key": "whisper_diarization",
        "name": "Whisper + Diarization",
        "description": "Best accuracy with speaker labels",
        "flow": "VAD → Whisper → Pyannote",
        "badge": "Needs HF token",
        "badge_color": "#f59e0b",
        "tag": "Best accuracy",
        "needs_whisper_panel": True,
    },
]

DEFAULT_MODE = "whisper_diarization"

# --------------------------------------------------------------------------
# Speaker color palette — 6 distinct colors that read well on the #0d1117
# dark background. Speaker N (1-indexed) → SPEAKER_COLORS[(N-1) % len(...)].
# Non-conforming labels fall back to enumeration index. Used for the Speaker
# column in the Segments table, the color swatch in the Speakers tab, and
# the speaker prefix in the Transcript tab.
# --------------------------------------------------------------------------
SPEAKER_COLORS: list[str] = [
    "#10b981",  # emerald (primary)
    "#f59e0b",  # amber
    "#ec4899",  # pink
    "#06b6d4",  # cyan
    "#a78bfa",  # violet
    "#84cc16",  # lime
]

# --------------------------------------------------------------------------
# Language names (50+) — code → display name
# --------------------------------------------------------------------------

LANGUAGE_NAMES: dict[str, str] = {
    "auto": "Auto-detect",
    "en": "English",
    "zh": "Chinese (Simplified)",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "hu": "Magyar",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "ar": "Arabic",
    "hi": "Hindi",
    "pt": "Portuguese",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "sv": "Swedish",
    "no": "Norwegian",
    "da": "Danish",
    "fi": "Finnish",
    "cs": "Czech",
    "el": "Greek",
    "he": "Hebrew",
    "id": "Indonesian",
    "ms": "Malay",
    "th": "Thai",
    "vi": "Vietnamese",
    "ro": "Romanian",
    "bg": "Bulgarian",
    "hr": "Croatian",
    "sr": "Serbian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "et": "Estonian",
    "fa": "Persian",
    "ur": "Urdu",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Punjabi",
    "ca": "Catalan",
    "gl": "Galician",
    "eu": "Basque",
    "af": "Afrikaans",
    "sw": "Swahili",
    "tl": "Tagalog",
    "cy": "Welsh",
    "ga": "Irish",
    "is": "Icelandic",
    "mk": "Macedonian",
    "az": "Azerbaijani",
    "kk": "Kazakh",
    "uz": "Uzbek",
    "mn": "Mongolian",
    "my": "Burmese",
    "km": "Khmer",
    "lo": "Lao",
    "ne": "Nepali",
    "si": "Sinhala",
}

# Ordered list of languages shown in the combo.
LANGUAGE_CODES: list[str] = list(LANGUAGE_NAMES.keys())


# --------------------------------------------------------------------------
# Transcription page
# --------------------------------------------------------------------------

class TranscriptionPage(BasePage):
    """The main transcription studio with a 3-mode selector."""

    # Queue row status icons
    ICON_QUEUED = "⏳"
    ICON_WORKING = "🔄"
    ICON_DONE = "✅"
    ICON_ERROR = "❌"

    def __init__(self, ctx, title: str = "Transcription", subtitle: str = ""):
        super().__init__(
            ctx,
            title,
            subtitle or "Drag, drop, transcribe — batch speech-to-text",
        )

        # ----- State ----------------------------------------------------
        # Only one worker at a time — the PipelineWorker handles every mode.
        self._pipeline_worker: Optional[PipelineWorker] = None
        # Only show the diarization fallback warning once per session.
        self._engine_warning_shown: bool = False
        # Elapsed-time tracking.
        self._elapsed_timer: Optional[QTimer] = None
        self._elapsed_start: float = 0.0
        self._elapsed_seconds: float = 0.0
        # Total/done counters (for progress display).
        self._total_files: int = 0
        self._done_files: int = 0
        # Track which file is currently being processed (for row updates).
        self._current_pipeline_file: Optional[str] = None
        # Per-item statistics — kept for the Statistics tab.
        self._stats_per_item: dict[str, dict] = {}
        # Store ALL results: item_id → (filename, text, segments, stats)
        # so the user can switch between results for different files.
        self._results_store: dict[str, tuple] = {}
        # Track the item currently displayed in the results panel.
        self._current_result_item: Optional[str] = None
        # Map item_id → (filename, path). Used by the worker + history entries.
        self._items: dict[str, tuple[str, str]] = {}
        self._run_ids: list[str] = []        # rows of the current run, in order
        self._finished_ids: set[str] = set()  # rows already transcribed
        # Selected mode key (always "whisper_diarization" now — MOSS was
        # removed in V2.1). Kept as instance state so legacy saved settings
        # that say "moss_e2e" or "whisper_only" get cleanly normalized back
        # to DEFAULT_MODE by _restore_mode_from_settings.
        self._selected_mode: str = DEFAULT_MODE
        # Speaker rename map: original label (e.g. "Speaker 1") → user name
        # (e.g. "Tomi"). Reset whenever the user switches to a different
        # result file. Applied to the Segments table, Transcript tab, and
        # all exports.
        self._speaker_names: dict[str, str] = {}

        # ----- Layout ---------------------------------------------------
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background-color: transparent; }")
        container = QWidget()
        self._container_layout = QVBoxLayout(container)
        self._container_layout.setContentsMargins(0, 0, 8, 0)
        self._container_layout.setSpacing(12)

        self._build_mode_and_files()
        # V2.4 (Issue 2 — Fix-CW-Speakers-UI-Quality): _build_file_queue()
        # was removed — the file list + Remove/Clear buttons are now built
        # INSIDE _build_mode_and_files() (in the "Add Files" group on the
        # right side). One panel instead of two → saves vertical space.
        # V2.4 (Issue 3 — Fix-CW-Speakers-UI-Quality): Common Options and
        # Whisper Advanced Options go side by side in a QHBoxLayout instead
        # of stacked vertically. _build_options_card() builds self._options_group
        # and _build_whisper_advanced() builds self._whisper_group — neither
        # adds itself to the container directly; we add both to the row here.
        self._build_options_card()
        self._build_whisper_advanced()
        options_row = QHBoxLayout()
        options_row.setSpacing(10)
        options_row.setContentsMargins(0, 0, 0, 0)
        options_row.addWidget(self._options_group, 1)
        options_row.addWidget(self._whisper_group, 1)
        self._container_layout.addLayout(options_row)
        self._build_action_bar()
        self._build_results_card()

        self._container_layout.addStretch()
        scroll.setWidget(container)
        self.content_layout.addWidget(scroll)

        # ----- Initial population ---------------------------------------
        self._populate_language_combo()
        self._restore_mode_from_settings()
        self._refresh_mode_visibility()
        self._load_whisper_settings()
        # V2.2 (ModularASR-Registry-Capabilities): restore the saved ASR
        # engine and apply capability-driven visibility. Done AFTER
        # _build_whisper_advanced() so the radio buttons exist when
        # _on_engine_changed tries to show/hide them.
        self._restore_engine_from_settings()
        self._update_action_state()

    # ============================================================ MODE + FILES
    def _build_mode_and_files(self) -> None:
        """Build mode selector (left) + file drop zone (right) in one row."""
        outer = QHBoxLayout()
        outer.setSpacing(10)
        outer.setContentsMargins(0, 0, 0, 0)

        # ── LEFT: Mode selector (vertical cards) ──
        mode_group = QGroupBox("Transcription Mode")
        mode_group.setStyleSheet(self._group_style())
        mode_layout = QVBoxLayout(mode_group)
        mode_layout.setContentsMargins(12, 16, 12, 12)
        mode_layout.setSpacing(6)

        self._mode_button_group = QButtonGroup(self)
        self._mode_button_group.setExclusive(True)
        self._mode_buttons: dict[str, QPushButton] = {}

        for mode_def in MODE_DEFINITIONS:
            card = self._build_mode_card(mode_def)
            self._mode_button_group.addButton(card)
            self._mode_buttons[mode_def["key"]] = card
            card.clicked.connect(self._on_mode_card_clicked)
            mode_layout.addWidget(card)

        mode_layout.addStretch()
        outer.addWidget(mode_group, 1)

        # ── RIGHT: Drop zone + browse buttons + file list + Remove/Clear ──
        # V2.4 (Issue 2 — Fix-CW-Speakers-UI-Quality): the file list + Remove/
        # Clear buttons were moved here from the now-deleted _build_file_queue()
        # method. One panel ("Add Files") instead of two → saves vertical space
        # and groups everything file-related together (drop zone, browse, list,
        # queue management). The drop zone + browse buttons get their natural
        # height; the file list gets stretch=1 so it fills the remaining space.
        files_group = QGroupBox("Add Files")
        files_group.setStyleSheet(self._group_style())
        files_layout = QVBoxLayout(files_group)
        files_layout.setContentsMargins(12, 16, 12, 12)
        files_layout.setSpacing(8)

        self._drop_zone = _DropZone()
        self._drop_zone.setMinimumHeight(80)
        self._drop_zone.files_dropped.connect(self._add_files)
        files_layout.addWidget(self._drop_zone)

        b_browse = QPushButton("Browse Files")
        b_browse.setObjectName("folder_btn")
        b_browse.setCursor(Qt.PointingHandCursor)
        b_browse.clicked.connect(self._browse_files)
        files_layout.addWidget(b_browse)

        b_folder = QPushButton("Browse Folder")
        b_folder.setObjectName("folder_btn")
        b_folder.setCursor(Qt.PointingHandCursor)
        b_folder.clicked.connect(self._browse_folder)
        files_layout.addWidget(b_folder)

        # File queue list (moved from _build_file_queue). Stretch=1 so it
        # fills the vertical space between the browse buttons and the
        # Remove/Clear row.
        self._file_list = QListWidget()
        self._file_list.setMinimumHeight(120)
        self._file_list.setSelectionMode(QListWidget.ExtendedSelection)
        self._file_list.setStyleSheet(
            """
            QListWidget {
                background-color: #0d1117; border: 1px solid #21262d;
                border-radius: 6px; color: #e6edf3;
            }
            QListWidget::item { padding: 6px 8px; }
            QListWidget::item:selected {
                background-color: #1c232c; border-left: 2px solid #10b981;
            }
            """
        )
        files_layout.addWidget(self._file_list, 1)

        # Remove / Clear buttons row — same handlers as before
        # (_remove_selected / _clear_queue). Placed inside the "Add Files"
        # group so the queue management lives next to the queue itself.
        btns = QHBoxLayout()
        btns.setSpacing(6)
        b_remove = QPushButton("Remove")
        b_remove.clicked.connect(self._remove_selected)
        b_clear = QPushButton("Clear all")
        b_clear.clicked.connect(self._clear_queue)
        for b in (b_remove, b_clear):
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(self._button_style())
            btns.addWidget(b)
        btns.addStretch()
        files_layout.addLayout(btns)

        outer.addWidget(files_group, 1)
        self._container_layout.addLayout(outer)

    def _build_mode_card(self, mode_def: dict) -> QPushButton:
        """Build a clean, compact mode card — name + badge only."""
        card = QPushButton()
        card.setObjectName("modeCard")
        card.setCheckable(True)
        card.setCursor(Qt.PointingHandCursor)
        card.setMinimumHeight(50)
        card.setText("")

        inner = QHBoxLayout(card)
        inner.setContentsMargins(12, 8, 12, 8)
        inner.setSpacing(8)

        # Left: name + description (vertical)
        text_col = QVBoxLayout()
        text_col.setSpacing(0)
        text_col.setContentsMargins(0, 0, 0, 0)

        name_label = QLabel(mode_def["name"])
        name_label.setStyleSheet(
            "color: #e6edf3; font-size: 13px; font-weight: 700; background: transparent;"
        )
        text_col.addWidget(name_label)

        desc_label = QLabel(mode_def["description"])
        desc_label.setStyleSheet(
            "color: #8b949e; font-size: 10px; background: transparent;"
        )
        text_col.addWidget(desc_label)

        inner.addLayout(text_col, 1)

        # Right: badge
        badge = QLabel(mode_def["badge"])
        badge.setStyleSheet(
            f"background-color: {mode_def['badge_color']}22;"
            f"color: {mode_def['badge_color']};"
            f"border: 1px solid {mode_def['badge_color']}55;"
            " border-radius: 4px; padding: 3px 8px;"
            " font-size: 9px; font-weight: 600;"
        )
        inner.addWidget(badge, 0)

        card._mode_key = mode_def["key"]  # type: ignore[attr-defined]
        return card

    def _apply_mode_card_style(self, mode_key: str) -> None:
        """Apply the selected/unselected stylesheet to each mode card."""
        for key, btn in self._mode_buttons.items():
            if key == mode_key:
                btn.setStyleSheet(
                    """
                    QPushButton#modeCard {
                        background-color: #0f1f1a;
                        border: 2px solid #10b981;
                        border-radius: 8px;
                        padding: 8px 12px;
                        text-align: left;
                    }
                    QPushButton#modeCard:hover {
                        border-color: #34d399;
                        background-color: #112822;
                    }
                    """
                )
                btn.setChecked(True)
            else:
                btn.setStyleSheet(
                    """
                    QPushButton#modeCard {
                        background-color: #0d1117;
                        border: 1px solid #30363d;
                        border-radius: 8px;
                        padding: 8px 12px;
                        text-align: left;
                    }
                    QPushButton#modeCard:hover {
                        border-color: #10b981;
                        background-color: #11161d;
                    }
                    """
                )
                btn.setChecked(False)

    @Slot(bool)
    def _on_mode_card_clicked(self, checked: bool) -> None:
        """A mode card was clicked — find which one and update selection."""
        sender = self.sender()
        if sender is None:
            return
        mode_key = getattr(sender, "_mode_key", None)
        if not mode_key:
            return
        self._select_mode(mode_key)

    def _select_mode(self, mode_key: str) -> None:
        """Set the active mode and update everything that depends on it."""
        if mode_key not in self._mode_buttons:
            return
        self._selected_mode = mode_key
        self._apply_mode_card_style(mode_key)
        self._refresh_mode_visibility()
        # Persist to settings.
        try:
            self.ctx.settings.set("transcription_mode", mode_key)
        except Exception:
            pass
        # Log the mode change.
        mode_name = next(
            (m["name"] for m in MODE_DEFINITIONS if m["key"] == mode_key),
            mode_key,
        )
        self.log(f"Mode selected: {mode_name}")
        self._update_action_state()

    def _restore_mode_from_settings(self) -> None:
        """Restore the saved mode from settings, falling back to default."""
        try:
            saved = self.ctx.settings.get("transcription_mode", DEFAULT_MODE)
        except Exception:
            saved = DEFAULT_MODE
        if saved not in self._mode_buttons:
            saved = DEFAULT_MODE
        # _select_mode also persists, but that's fine — it's a no-op write.
        self._select_mode(saved)

    def _refresh_mode_visibility(self) -> None:
        """Show/hide the Whisper Advanced Options panel based on the mode.

        With only one mode (whisper_diarization) the panel is always shown.
        The branching is kept for symmetry with the previous multi-mode
        implementation and so the panel auto-shows if a legacy mode key ever
        falls through to DEFAULT_MODE.
        """
        mode_def = next(
            (m for m in MODE_DEFINITIONS if m["key"] == self._selected_mode),
            None,
        )
        if mode_def is None:
            show_whisper = False
        else:
            show_whisper = mode_def.get("needs_whisper_panel", False)

        self._whisper_group.setVisible(show_whisper)
        self._whisper_group.setMaximumHeight(16777215 if show_whisper else 0)

    # ============================================================ DROPZONE
    # M1: _build_drop_zone() was merged into _build_mode_and_files() above.
    # The browse handlers (_browse_files, _browse_folder) and _add_files
    # are still here — they're called from the "Browse Files" / "Browse
    # Folder" buttons inside the new combined section.

    @Slot()
    def _browse_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(ALL_SUPPORTED_FORMATS))
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select audio / video files", "", f"Media ({exts})"
        )
        if paths:
            self._add_files(paths)

    @Slot()
    def _browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select folder")
        if not folder:
            return
        collected: list[str] = []
        for root, _dirs, files in os.walk(folder):
            for f in files:
                p = os.path.join(root, f)
                if is_supported_file(p):
                    collected.append(p)
        if collected:
            self._add_files(collected)
        else:
            self.log("No supported media files found in that folder.")

    @Slot(list)
    def _add_files(self, paths: list[str]) -> None:
        added = 0
        for p in paths:
            if not p:
                continue
            if not is_supported_file(p):
                self.log(f"Skipping unsupported file: {p}")
                continue
            if not os.path.exists(p):
                self.log(f"File does not exist: {p}")
                continue
            item_id = str(uuid.uuid4())
            filename = os.path.basename(p)
            self._items[item_id] = (filename, p)
            row = QListWidgetItem(f"{self.ICON_QUEUED}  {filename}")
            row.setData(Qt.UserRole, item_id)
            row.setToolTip(p)
            self._file_list.addItem(row)
            added += 1
        if added:
            self.log(f"Added {added} file(s) to the queue.")
        self._update_action_state()

    # ============================================================ QUEUE
    # V2.4 (Issue 2 — Fix-CW-Speakers-UI-Quality): _build_file_queue() was
    # REMOVED — the file list + Remove/Clear buttons are now built inside
    # _build_mode_and_files() (in the "Add Files" group on the right side).
    # This merges the two separate panels into one and saves vertical space.
    # The handlers (_remove_selected, _clear_queue, _set_row_status,
    # _set_row_status_by_filename) are unchanged — they reference
    # self._file_list which is now created earlier in the build sequence.

    @Slot()
    def _remove_selected(self) -> None:
        for item in self._file_list.selectedItems():
            item_id = item.data(Qt.UserRole)
            self._items.pop(item_id, None)
            self._stats_per_item.pop(item_id, None)
            self._file_list.takeItem(self._file_list.row(item))
        self._update_action_state()

    @Slot()
    def _clear_queue(self) -> None:
        self._file_list.clear()
        self._items.clear()
        self._stats_per_item.clear()
        self._update_action_state()

    def _set_row_status(self, item_id: str, icon: str, suffix: str = "") -> None:
        for i in range(self._file_list.count()):
            it = self._file_list.item(i)
            if it.data(Qt.UserRole) == item_id:
                name = self._items.get(item_id, ("", ""))[0]
                it.setText(f"{icon}  {name}{(' — ' + suffix) if suffix else ''}")
                return

    def _set_row_status_by_filename(
        self, filename: str, icon: str, suffix: str = ""
    ) -> None:
        """Set the row of the file being processed (pipeline callbacks).

        Files are processed in order, so of two files with the same name the
        first one that is not finished in this run is meant.
        """
        for item_id in self._run_ids:
            if self._items.get(item_id, ("",))[0] == filename:
                self._set_row_status(item_id, icon, suffix)
                if icon == self.ICON_DONE:
                    self._finished_ids.add(item_id)
                if icon in (self.ICON_DONE, self.ICON_ERROR):
                    self._run_ids.remove(item_id)
                return

    # ============================================================ OPTIONS
    def _build_options_card(self) -> None:
        group = QGroupBox("Common Options")
        group.setStyleSheet(self._group_style())
        layout = QGridLayout(group)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(8)

        # ── V2.2 (ModularASR-Registry-Capabilities): ASR engine selector ──
        # The dropdown is populated from the AsrEngineRegistry. Each engine
        # declares its capabilities at registration time; the UI reacts to
        # those capabilities (see _on_engine_changed) — NOT to engine names.
        # Adding a new engine = register it + it appears here automatically.
        from ...asr.registry import AsrEngineRegistry
        engine_row = QHBoxLayout()
        engine_row.setSpacing(8)
        engine_row.addWidget(QLabel("ASR Engine:"))
        self._engine_combo = QComboBox()
        self._engine_combo.setMinimumWidth(200)
        # Populate from the registry. Each item carries the display_name as
        # its visible text and the engine_id as its userData (retrievable via
        # currentData()). If the registry is empty (shouldn't happen —
        # asr/__init__.py imports the engines package which registers
        # faster_whisper), we fall back to a single hardcoded entry so the
        # UI still renders.
        factories = AsrEngineRegistry.list_factories()
        if not factories:
            self._engine_combo.addItem("Faster-Whisper (CT2)", "faster_whisper")
        else:
            for factory in factories:
                self._engine_combo.addItem(factory.display_name, factory.engine_id)
        self._engine_combo.setToolTip(
            "Which ASR engine to use for transcription. Available options "
            "and their capabilities are discovered automatically from the "
            "engine registry — the options below adapt to the selected "
            "engine's capabilities."
        )
        engine_row.addWidget(self._engine_combo, 1)
        engine_row.addStretch()
        layout.addLayout(engine_row, 0, 0, 1, 2)

        layout.addWidget(QLabel("Language:"), 1, 0)
        self._lang_combo = QComboBox()
        self._lang_combo.setMinimumWidth(200)
        layout.addWidget(self._lang_combo, 1, 1)
        # Keep a reference to the hotwords label so _on_engine_changed can
        # show/hide it together with the line edit (capability-driven).
        self._hotwords_label = QLabel("Hotwords:")
        layout.addWidget(self._hotwords_label, 2, 0)
        self._hotwords_edit = QLineEdit()
        self._hotwords_edit.setPlaceholderText(
            "Comma-separated bias terms (model-dependent)"
        )
        layout.addWidget(self._hotwords_edit, 2, 1)

        # ── V2.3 (CrisperWhisper-Integration-UI): Verbatim/Intended mode ──
        # Capability-driven — only shown if the selected engine supports BOTH
        # modes (currently only CrisperWhisper). Visibility is flipped in
        # _on_engine_changed() based on caps.supports_verbatim and
        # caps.supports_intended. Faster-Whisper (the default engine) hides
        # this row entirely; the engine uses its internal default mode.
        self._mode_label = QLabel("Transcription mode:")
        self._mode_label.setToolTip(
            "• Verbatim — preserve exactly what was spoken (fillers, stutters, "
            "  false starts, vocal events like [UM], [LAUGHTER]).\n"
            "• Intended — clean, readable transcript (numbers/dates formatted, "
            "  disfluencies removed).\n\n"
            "Only available for engines that support both modes (e.g. CrisperWhisper)."
        )
        layout.addWidget(self._mode_label, 3, 0)
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("Verbatim (what was said)", "verbatim")
        self._mode_combo.addItem("Intended (what was meant)", "intended")
        self._mode_combo.setToolTip(self._mode_label.toolTip())
        layout.addWidget(self._mode_combo, 3, 1)
        # Initially hidden — _on_engine_changed() shows it for CrisperWhisper.
        self._mode_label.setVisible(False)
        self._mode_combo.setVisible(False)

        # Speaker count bounds (for Pyannote diarization)
        # Helps when auto-detect misses speakers (e.g. 3 detected as 2)
        speaker_row = QHBoxLayout()
        speaker_row.setSpacing(8)
        speaker_row.addWidget(QLabel("Speakers:"))
        self._min_speakers_spin = QSpinBox()
        self._min_speakers_spin.setRange(0, 20)
        self._min_speakers_spin.setValue(0)
        self._min_speakers_spin.setToolTip(
            "Minimum number of speakers (0 = auto-detect). "
            "Set to 2+ if Pyannote misses speakers."
        )
        self._max_speakers_spin = QSpinBox()
        self._max_speakers_spin.setRange(0, 20)
        self._max_speakers_spin.setValue(0)
        self._max_speakers_spin.setToolTip(
            "Maximum number of speakers (0 = no limit). "
            "Set to prevent over-splitting."
        )
        speaker_row.addWidget(self._min_speakers_spin)
        speaker_row.addWidget(QLabel("to"))
        speaker_row.addWidget(self._max_speakers_spin)
        speaker_row.addStretch()
        layout.addLayout(speaker_row, 4, 1)

        # ── V2.4 (Issue 4 — Fix-CW-Speakers-UI-Quality): CrisperWhisper
        # model size selector ──
        # CrisperWhisper 2.0 ships in four sizes (Large / Turbo / Medium /
        # Small). The selector is engine-specific — only shown when the
        # CrisperWhisper engine is selected (visibility flipped in
        # _on_engine_changed via a direct engine_id check, the same pattern
        # used for the Whisper Advanced Options panel). Faster-Whisper hides
        # this row entirely — it has its own model selector on the Models
        # page (the model_id is bound at construction time via the model
        # registry, not via this mechanism).
        #
        # The chosen size flows: UI combo → advanced_options dict (key
        # "crisperwhisper_model_size") → PipelineWorker → EnginePool.get_asr(
        # model_size=...) → CrisperWhisperAsrEngine.set_model_size() BEFORE
        # load(). The pool uses a size-aware cache key so different sizes
        # coexist in the cache (switching Large→Turbo loads Turbo without
        # evicting the cached Large instance).
        self._cw_size_label = QLabel("Model size:")
        self._cw_size_label.setToolTip(
            "CrisperWhisper model size. Larger = better quality, slower.\n"
            "• Large — best quality (default)\n"
            "• Turbo — fastest, slight quality drop\n"
            "• Medium — good tradeoff\n"
            "• Small — smallest, fastest"
        )
        layout.addWidget(self._cw_size_label, 5, 0)
        self._cw_size_combo = QComboBox()
        self._cw_size_combo.addItem("Large (best)", "large")
        self._cw_size_combo.addItem("Turbo (fast)", "turbo")
        self._cw_size_combo.addItem("Medium", "medium")
        self._cw_size_combo.addItem("Small", "small")
        self._cw_size_combo.setToolTip(self._cw_size_label.toolTip())
        layout.addWidget(self._cw_size_combo, 5, 1)
        # Initially hidden — _on_engine_changed() shows it for CrisperWhisper.
        self._cw_size_label.setVisible(False)
        self._cw_size_combo.setVisible(False)

        layout.setColumnStretch(1, 1)
        # V2.4 (Issue 4): store the group as self._options_group instead of
        # adding it directly to the container. The caller (__init__) now
        # places self._options_group and self._whisper_group side by side in
        # a QHBoxLayout (Issue 3 — Common + Advanced side by side). This
        # method just builds the widget tree and stashes the reference; the
        # layout placement is the caller's responsibility.
        self._options_group = group

        # Wire up the engine selector AFTER the combo is populated and all
        # the capability-affected widgets exist. Use currentIndexChanged so
        # the initial selection also triggers a capability refresh.
        self._engine_combo.currentIndexChanged.connect(self._on_engine_changed)

    def _populate_language_combo(self) -> None:
        self._lang_combo.blockSignals(True)
        self._lang_combo.clear()
        for code in LANGUAGE_CODES:
            name = LANGUAGE_NAMES.get(code, code.upper())
            self._lang_combo.addItem(name, code)
        # Try to restore saved language.
        saved = self.ctx.settings.get("default_language", "auto")
        for i in range(self._lang_combo.count()):
            if self._lang_combo.itemData(i) == saved:
                self._lang_combo.setCurrentIndex(i)
                break
        self._lang_combo.blockSignals(False)

    # =========================================== ENGINE SELECTOR (V2.2)
    @Slot(int)
    def _on_engine_changed(self, idx: int) -> None:
        """React to a change in the ASR engine selector.

        V2.2 (ModularASR-Registry-Capabilities): the UI shows/hides options
        based on the selected engine's declared capabilities — NOT based on
        the engine's name. This is the single point where capability flags
        drive UI visibility. Adding a new engine with different capabilities
        requires NO changes here — the new engine just declares its
        capabilities at registration time and this method reacts automatically.
        """
        from ...asr.registry import AsrEngineRegistry

        if not hasattr(self, "_engine_combo"):
            # Defensive: signal may fire during construction before the combo
            # is fully wired. Bail out — the post-construction capability
            # refresh in __init__ handles the initial state.
            return

        engine_id = self._engine_combo.currentData() or "faster_whisper"

        # ── Pre-flight check: is the selected engine's package installed? ──
        # If the user selects CrisperWhisper but the crisperwhisper package
        # isn't installed, show a clear dialog with the install command and
        # offer to switch back to faster-whisper. This prevents the confusing
        # "EngineLoadError" crash that happens when they click Start.
        if engine_id == "crisper_whisper":
            try:
                import crisperwhisper  # noqa: F401
            except ImportError:
                from PySide6.QtWidgets import QMessageBox
                reply = QMessageBox.warning(
                    self,
                    "CrisperWhisper not installed",
                    "The CrisperWhisper package is not installed in this environment.\n\n"
                    "To use CrisperWhisper, install it with:\n"
                    "    pip install crisperwhisper[transformers]\n\n"
                    "Run this in the app's venv:\n"
                    "    venv\\Scripts\\pip install crisperwhisper[transformers]\n\n"
                    "Click 'OK' to switch back to Faster-Whisper, or 'Cancel' to "
                    "keep CrisperWhisper selected (transcription will fail until "
                    "the package is installed).",
                    QMessageBox.Ok | QMessageBox.Cancel,
                    QMessageBox.Ok,
                )
                if reply == QMessageBox.Ok:
                    # Switch back to faster-whisper
                    for i in range(self._engine_combo.count()):
                        if self._engine_combo.itemData(i) == "faster_whisper":
                            self._engine_combo.setCurrentIndex(i)
                            break
                    return
                # User chose Cancel — let them keep CrisperWhisper selected
                # (they'll get the error on Start, but at least they know why)

        caps = AsrEngineRegistry.get_capabilities(engine_id)

        # ── Hotwords / initial prompt ──
        # Show the hotwords field if the engine supports EITHER true hotword
        # boosting OR an initial prompt (faster-whisper uses initial_prompt as
        # a hotword-biasing mechanism — see FASTER_WHISPER_CAPABILITIES).
        supports_hotwords_or_prompt = bool(
            caps.supports_hotwords or caps.supports_initial_prompt
        )
        self._hotwords_edit.setVisible(supports_hotwords_or_prompt)
        self._hotwords_label.setVisible(supports_hotwords_or_prompt)

        # ── Verbatim / Intended mode toggle (V2.3 — CrisperWhisper-Integration-UI) ──
        # Show the mode toggle only if the engine supports BOTH modes. If only
        # verbatim is supported (or neither), the toggle is hidden — the engine
        # uses its default mode internally. CrisperWhisper declares both flags
        # True; faster-whisper declares both False (it has no mode concept).
        if hasattr(self, "_mode_label") and hasattr(self, "_mode_combo"):
            show_mode = bool(
                caps.supports_verbatim and caps.supports_intended
            )
            self._mode_label.setVisible(show_mode)
            self._mode_combo.setVisible(show_mode)

        # ── V2.4 (Issue 4 — Fix-CW-Speakers-UI-Quality): CrisperWhisper model
        # size selector ──
        # Engine-specific UI: the "Model size" dropdown (Large / Turbo / Medium
        # / Small) is shown ONLY for CrisperWhisper. Faster-Whisper has its
        # own model registry (the model_id is bound at construction time via
        # the model_manager, not via this dropdown), so we hide the row for FW.
        # This is the SECOND place in this method where engine identity matters
        # for UI visibility (the first is the Whisper Advanced Options panel
        # below); both are engine-specific by design and noted in comments.
        if hasattr(self, "_cw_size_label") and hasattr(self, "_cw_size_combo"):
            show_cw_size = (engine_id == "crisper_whisper")
            self._cw_size_label.setVisible(show_cw_size)
            self._cw_size_combo.setVisible(show_cw_size)
            # Persist the model size selection when the user changes it
            if show_cw_size:
                try:
                    self.ctx.settings.set("crisperwhisper_model_size",
                                          self._cw_size_combo.currentData() or "large")
                except Exception:
                    pass

        # ── Translate task ──
        # The "translate → English" radio button lives in the Whisper Advanced
        # Options panel. Show it only if the engine supports translation.
        # If the engine doesn't support translate and the user had it
        # selected, fall back to "transcribe" so the next run doesn't fail.
        if hasattr(self, "_task_translate"):
            self._task_translate.setVisible(caps.supports_translate)
            if not caps.supports_translate and self._task_translate.isChecked():
                self._task_transcribe.setChecked(True)

        # ── Whisper Advanced Options panel visibility ──
        # This panel is faster-whisper-specific (beam_size, temperature,
        # condition_on_prev_tokens, etc.). CrisperWhisper has its own API
        # with different parameters (mode, longform_strategy,
        # hallucination_mitigation) — those are controlled by the
        # verbatim/intended toggle above, not this panel.
        # NOTE: this is the ONE place where engine identity matters for UI
        # visibility (the panel is engine-specific by design). The rest of
        # this method uses capability flags, which is the right pattern
        # for engine-agnostic UI.
        if hasattr(self, "_whisper_group"):
            show_advanced = (engine_id == "faster_whisper")
            self._whisper_group.setVisible(show_advanced)
            self._whisper_group.setMaximumHeight(
                16777215 if show_advanced else 0
            )

        # Log the change so the user sees which engine is active.
        try:
            display = self._engine_combo.currentText()
            self.log(f"ASR engine: {display} (id={engine_id})")
        except Exception:
            pass

    def _restore_engine_from_settings(self) -> None:
        """Restore the saved ASR engine selection, falling back to default.

        Saved engine_ids that are no longer registered (e.g. an engine that
        was uninstalled) fall back to the first registered engine — typically
        faster_whisper.
        """
        try:
            saved = self.ctx.settings.get("asr_engine_id", "faster_whisper")
        except Exception:
            saved = "faster_whisper"
        # Find the combo index whose userData matches `saved`. If not found
        # (engine was uninstalled), fall back to index 0.
        target_idx = 0
        for i in range(self._engine_combo.count()):
            if self._engine_combo.itemData(i) == saved:
                target_idx = i
                break
        self._engine_combo.blockSignals(True)
        self._engine_combo.setCurrentIndex(target_idx)
        self._engine_combo.blockSignals(False)
        # Manually trigger the capability refresh (blockSignals suppressed
        # the automatic currentIndexChanged emission).
        self._on_engine_changed(target_idx)
        # Persist the (possibly-corrected) engine_id.
        try:
            self.ctx.settings.set(
                "asr_engine_id", self._engine_combo.currentData(),
            )
        except Exception:
            pass

    # ===================================================== WHISPER OPTIONS
    def _build_whisper_advanced(self) -> None:
        self._whisper_group = QGroupBox("Whisper Advanced Options")
        self._whisper_group.setStyleSheet(self._group_style())
        layout = QGridLayout(self._whisper_group)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(8)

        # --- Top row: Edit toggle + Reset button ---
        top_row = QHBoxLayout()
        top_row.addStretch()
        self._edit_toggle = QPushButton("Locked")
        self._edit_toggle.setCheckable(True)
        self._edit_toggle.setToolTip(
            "Click to unlock the advanced options for editing.\n"
            "When locked, scrolling over a spinbox won't accidentally change its value."
        )
        self._edit_toggle.clicked.connect(self._on_edit_toggle)
        top_row.addWidget(self._edit_toggle)

        self._reset_btn = QPushButton("Reset")
        self._reset_btn.setToolTip("Reset all advanced options to their default values.")
        self._reset_btn.clicked.connect(self._reset_whisper_defaults)
        top_row.addWidget(self._reset_btn)
        layout.addLayout(top_row, 0, 0, 1, 2)

        row = 1  # start after the top row

        # Task (transcribe / translate) — radio group
        task_label = QLabel("Task:")
        task_label.setToolTip(
            "• transcribe — convert speech to text in the SAME language as the audio.\n"
            "• translate — translate the speech to ENGLISH text.\n\n"
            "Whisper only translates TO English, not from English to other languages."
        )
        layout.addWidget(task_label, row, 0)
        self._task_group = QButtonGroup(self)
        self._task_transcribe = QRadioButton("transcribe")
        self._task_transcribe.setToolTip("Transcribe speech to text in the original language.")
        self._task_translate = QRadioButton("translate → English")
        self._task_translate.setToolTip(
            "Translate speech to English text.\n"
            "The SOURCE language is auto-detected (or use the Language selector below).\n"
            "The OUTPUT is always English."
        )
        self._task_transcribe.setChecked(True)
        self._task_group.addButton(self._task_transcribe)
        self._task_group.addButton(self._task_translate)
        task_row = QHBoxLayout()
        task_row.addWidget(self._task_transcribe)
        task_row.addWidget(self._task_translate)
        task_row.addStretch()
        layout.addLayout(task_row, row, 1)
        row += 1

        # Beam size
        beam_label = QLabel("Beam size:")
        beam_label.setToolTip(
            "Number of beams for beam search.\n"
            "• 1 = greedy (fastest, default)\n"
            "• Higher = better quality but slower\n"
            "Range: 1–10"
        )
        layout.addWidget(beam_label, row, 0)
        self._beam_spin = QSpinBox()
        self._beam_spin.setRange(1, 10)
        self._beam_spin.setValue(1)
        self._beam_spin.setToolTip(beam_label.toolTip())
        layout.addWidget(self._beam_spin, row, 1)
        row += 1

        # Temperature
        temp_label = QLabel("Temperature:")
        temp_label.setToolTip(
            "Temperature fallback ladder (comma-separated).\n"
            "Whisper tries the first temperature; if the result has low confidence,\n"
            "it retries with the next higher temperature.\n"
            "• 0.0 = deterministic (best for clean audio)\n"
            "• 1.0 = most random (best for noisy/unusual audio)\n"
            "Default: 0.0,0.2,0.4,0.6,0.8,1.0"
        )
        layout.addWidget(temp_label, row, 0)
        self._temp_edit = QLineEdit()
        self._temp_edit.setPlaceholderText("0.0,0.2,0.4,0.6,0.8,1.0")
        self._temp_edit.setToolTip(temp_label.toolTip())
        layout.addWidget(self._temp_edit, row, 1)
        row += 1

        # Chunk length
        chunk_label = QLabel("Chunk length (s):")
        chunk_label.setToolTip(
            "Length of audio chunks in seconds for long-form transcription.\n"
            "• 30 = optimal for Whisper (its receptive field is 30s)\n"
            "• Smaller = more boundary artifacts; Larger = more memory\n"
            "Range: 10–60"
        )
        layout.addWidget(chunk_label, row, 0)
        self._chunk_spin = QSpinBox()
        self._chunk_spin.setRange(10, 60)
        self._chunk_spin.setValue(30)
        self._chunk_spin.setToolTip(chunk_label.toolTip())
        layout.addWidget(self._chunk_spin, row, 1)
        row += 1

        # Batch size
        batch_label = QLabel("Batch size:")
        batch_label.setToolTip(
            "Number of chunks processed in parallel.\n"
            "• 1 = sequential (safest, default)\n"
            "• Higher = faster but uses more VRAM\n"
            "Range: 1–32"
        )
        layout.addWidget(batch_label, row, 0)
        self._batch_spin = QSpinBox()
        self._batch_spin.setRange(1, 32)
        self._batch_spin.setValue(1)
        self._batch_spin.setToolTip(batch_label.toolTip())
        layout.addWidget(self._batch_spin, row, 1)
        row += 1

        # Word timestamps
        word_ts_label = QLabel("Word timestamps:")
        word_ts_label.setToolTip(
            "When enabled, Whisper returns word-level timestamps.\n"
            "When disabled, returns sentence-level timestamps (default).\n\n"
            "Word timestamps are more granular but slightly less accurate."
        )
        layout.addWidget(word_ts_label, row, 0)
        self._word_ts_check = QCheckBox("Enable word-level timestamps")
        self._word_ts_check.setToolTip(word_ts_label.toolTip())
        layout.addWidget(self._word_ts_check, row, 1)
        row += 1

        # Condition on previous tokens
        cond_label = QLabel("Condition on prev tokens:")
        cond_label.setToolTip(
            "Pass the previous chunk's output as context for the next chunk.\n"
            "Reduces hallucinations and repetition in long audio.\n"
            "Slightly slower. Default: off."
        )
        layout.addWidget(cond_label, row, 0)
        self._cond_check = QCheckBox("Enable")
        self._cond_check.setToolTip(cond_label.toolTip())
        layout.addWidget(self._cond_check, row, 1)
        row += 1

        # Compression ratio threshold
        comp_label = QLabel("Compression ratio:")
        comp_label.setToolTip(
            "If the zlib compression ratio of the output exceeds this threshold,\n"
            "Whisper retries with a higher temperature (hallucination prevention).\n"
            "• 2.4 = default (normal speech stays below it)\n"
            "• Lower = more aggressive retry\n"
            "Range: 1.0–10.0"
        )
        layout.addWidget(comp_label, row, 0)
        self._comp_spin = QDoubleSpinBox()
        self._comp_spin.setRange(1.0, 10.0)
        self._comp_spin.setSingleStep(0.05)
        self._comp_spin.setValue(2.4)
        self._comp_spin.setToolTip(comp_label.toolTip())
        layout.addWidget(self._comp_spin, row, 1)
        row += 1

        # No speech threshold
        ns_label = QLabel("No speech threshold:")
        ns_label.setToolTip(
            "If the probability of speech in a chunk is below this threshold,\n"
            "Whisper outputs nothing for that chunk (silence filtering).\n"
            "• 0.6 = default\n"
            "• Higher = more silence detected\n"
            "Range: 0.0–1.0"
        )
        layout.addWidget(ns_label, row, 0)
        self._ns_spin = QDoubleSpinBox()
        self._ns_spin.setRange(0.0, 1.0)
        self._ns_spin.setSingleStep(0.05)
        self._ns_spin.setValue(0.6)
        self._ns_spin.setToolTip(ns_label.toolTip())
        layout.addWidget(self._ns_spin, row, 1)
        row += 1

        # Logprob threshold
        lp_label = QLabel("Logprob threshold:")
        lp_label.setToolTip(
            "If the average log-probability of the output is below this threshold,\n"
            "Whisper retries with a higher temperature.\n"
            "• -1.0 = default\n"
            "• Higher (closer to 0) = more aggressive retry\n"
            "Range: -5.0 to 0.0"
        )
        layout.addWidget(lp_label, row, 0)
        self._lp_spin = QDoubleSpinBox()
        self._lp_spin.setRange(-5.0, 0.0)
        self._lp_spin.setSingleStep(0.1)
        self._lp_spin.setValue(-1.0)
        self._lp_spin.setToolTip(lp_label.toolTip())
        layout.addWidget(self._lp_spin, row, 1)
        row += 1

        # Max new tokens
        maxtok_label = QLabel("Max new tokens:")
        maxtok_label.setToolTip(
            "Maximum tokens generated per audio chunk.\n"
            "Whisper's HARD limit is 448 TOTAL tokens (prompt + generated).\n"
            "The prompt (special tokens + hotwords + prev-token context) takes\n"
            "30–150 tokens, so a high value here can exceed the limit.\n"
            "• 224 = safe default (leaves 224 for the prompt)\n"
            "• Higher = allows longer segments but may hit the 448 limit\n"
            "  (the engine auto-retries without the limit if this happens)\n"
            "Range: 64–400"
        )
        layout.addWidget(maxtok_label, row, 0)
        self._maxtok_spin = QSpinBox()
        self._maxtok_spin.setRange(64, 400)
        self._maxtok_spin.setValue(224)
        self._maxtok_spin.setToolTip(maxtok_label.toolTip())
        layout.addWidget(self._maxtok_spin, row, 1)
        row += 1

        layout.setColumnStretch(1, 1)
        # Hidden by default — only shown for Whisper modes.
        self._whisper_group.setVisible(False)
        self._whisper_group.setMaximumHeight(0)
        # V2.4 (Issue 3 — Fix-CW-Speakers-UI-Quality): do NOT add the group
        # to self._container_layout here. The caller (__init__) now places
        # self._options_group and self._whisper_group side by side in a
        # QHBoxLayout to save vertical space. self._whisper_group is already
        # stored as an instance attribute above, so the caller can pick it
        # up directly.

        # Lock all spinboxes by default (prevent accidental scroll edits).
        self._set_advanced_editable(False)

    def _set_advanced_editable(self, editable: bool) -> None:
        """Enable or disable all advanced option spinboxes/edits."""
        widgets = [
            self._beam_spin, self._temp_edit, self._chunk_spin,
            self._batch_spin, self._word_ts_check, self._cond_check,
            self._comp_spin, self._ns_spin, self._lp_spin, self._maxtok_spin,
            self._task_transcribe, self._task_translate,
        ]
        for w in widgets:
            w.setEnabled(editable)
            if hasattr(w, 'setFocusPolicy'):
                if editable:
                    w.setFocusPolicy(Qt.StrongFocus)
                else:
                    w.setFocusPolicy(Qt.NoFocus)

    @Slot(bool)
    def _on_edit_toggle(self, checked: bool) -> None:
        if checked:
            self._edit_toggle.setText("Editable")
        else:
            self._edit_toggle.setText("Locked")
        self._set_advanced_editable(checked)

    @Slot()
    def _reset_whisper_defaults(self) -> None:
        """Reset all Whisper advanced options to their default values."""
        self._task_transcribe.setChecked(True)
        self._task_translate.setChecked(False)
        self._beam_spin.setValue(1)
        self._temp_edit.setText("0.0,0.2,0.4,0.6,0.8,1.0")
        self._chunk_spin.setValue(30)
        self._batch_spin.setValue(1)
        self._word_ts_check.setChecked(False)
        self._cond_check.setChecked(False)
        self._comp_spin.setValue(2.4)
        self._ns_spin.setValue(0.6)
        self._lp_spin.setValue(-1.0)
        self._maxtok_spin.setValue(224)
        self.log("Whisper advanced options reset to defaults.")

    def _collect_whisper_settings(self) -> dict:
        return {
            "default_task": "translate" if self._task_translate.isChecked() else "transcribe",
            "default_beam_size": self._beam_spin.value(),
            "default_temperature": self._temp_edit.text().strip()
            or "0.0,0.2,0.4,0.6,0.8,1.0",
            "default_chunk_length_s": self._chunk_spin.value(),
            "default_batch_size": self._batch_spin.value(),
            "default_word_timestamps": self._word_ts_check.isChecked(),
            "default_condition_on_prev_tokens": self._cond_check.isChecked(),
            "default_compression_ratio_threshold": self._comp_spin.value(),
            "default_no_speech_threshold": self._ns_spin.value(),
            "default_logprob_threshold": self._lp_spin.value(),
            "default_max_new_tokens": self._maxtok_spin.value(),
        }

    def _load_whisper_settings(self) -> None:
        s = self.ctx.settings
        task = s.get("default_task", "transcribe")
        if task == "translate":
            self._task_translate.setChecked(True)
        else:
            self._task_transcribe.setChecked(True)
        self._beam_spin.setValue(int(s.get("default_beam_size", 1)))
        self._temp_edit.setText(s.get("default_temperature", "0.0,0.2,0.4,0.6,0.8,1.0"))
        self._chunk_spin.setValue(int(s.get("default_chunk_length_s", 30)))
        self._batch_spin.setValue(int(s.get("default_batch_size", 1)))
        self._word_ts_check.setChecked(bool(s.get("default_word_timestamps", False)))
        self._cond_check.setChecked(bool(s.get("default_condition_on_prev_tokens", False)))
        self._comp_spin.setValue(float(s.get("default_compression_ratio_threshold", 2.4)))
        self._ns_spin.setValue(float(s.get("default_no_speech_threshold", 0.6)))
        self._lp_spin.setValue(float(s.get("default_logprob_threshold", -1.0)))
        # Clamp max_new_tokens to 224 — the old default was 400/448 which
        # exceeds Whisper's 448-token limit when combined with the prompt.
        # The retry fallback handles it, but clamping avoids the unnecessary
        # retry + warning log on every transcription.
        saved_maxtok = int(s.get("default_max_new_tokens", 224))
        self._maxtok_spin.setValue(min(saved_maxtok, 224))

    def _save_whisper_settings(self) -> None:
        for k, v in self._collect_whisper_settings().items():
            self.ctx.settings.set(k, v)

    # ============================================================ ACTIONS
    def _build_action_bar(self) -> None:
        group = QGroupBox("Actions")
        group.setStyleSheet(self._group_style())
        layout = QGridLayout(group)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(8)

        # Single Start Transcription button (replaces old Start + Pipeline Mode).
        self._start_btn = QPushButton("Start Transcription")
        self._start_btn.setMinimumHeight(44)
        self._start_btn.setCursor(Qt.PointingHandCursor)
        self._start_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #10b981; color: #0d1117;
                border: none; border-radius: 6px;
                padding: 8px 32px; font-weight: 700; font-size: 13px;
            }
            QPushButton:hover { background-color: #34d399; }
            QPushButton:disabled { background-color: #1f2937; color: #4b5563; }
            """
        )
        self._start_btn.clicked.connect(self._on_start_clicked)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setMinimumHeight(44)
        self._cancel_btn.setCursor(Qt.PointingHandCursor)
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #ef4444; color: #fff;
                border: none; border-radius: 6px;
                padding: 8px 24px; font-weight: 700; font-size: 11px;
            }
            QPushButton:hover { background-color: #f87171; }
            QPushButton:disabled { background-color: #1f2937; color: #4b5563; }
            """
        )
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)

        layout.addWidget(self._start_btn, 0, 0)
        layout.addWidget(self._cancel_btn, 0, 1)

        # Processing indicator — animated waveform.
        from ..widgets.waveform_indicator import WaveformIndicator
        self._processing_indicator = WaveformIndicator(color="#10b981")
        self._processing_indicator.stop()
        layout.addWidget(self._processing_indicator, 0, 6)

        self._action_label = QLabel("Idle.")
        self._action_label.setStyleSheet("color: #8b949e; font-size: 10px;")
        layout.addWidget(self._action_label, 0, 2, 1, 2)

        self._elapsed_label = QLabel("00:00")
        self._elapsed_label.setStyleSheet(
            "color: #e6edf3; font-size: 11px; font-weight: 700;"
        )
        layout.addWidget(self._elapsed_label, 0, 4)

        self._action_progress = QProgressBar()
        self._action_progress.setRange(0, 100)
        self._action_progress.setValue(0)
        self._action_progress.setTextVisible(True)
        self._action_progress.setFixedHeight(18)
        self._action_progress.setStyleSheet(
            """
            QProgressBar {
                background-color: #21262d; border: none; border-radius: 4px;
                color: #e6edf3; text-align: center; font-size: 10px;
            }
            QProgressBar::chunk {
                background-color: #10b981; border-radius: 4px;
            }
            """
        )
        layout.addWidget(self._action_progress, 1, 0, 1, 7)
        layout.setColumnStretch(2, 1)
        self._container_layout.addWidget(group)

    def _update_action_state(self) -> None:
        """Update the Start/Cancel button enabled state."""
        has_files = self._file_list.count() > 0
        busy = (
            self._pipeline_worker is not None
            and self._pipeline_worker.isRunning()
        )
        self._start_btn.setEnabled(has_files and not busy)
        self._cancel_btn.setEnabled(busy)

    @Slot()
    def _on_start_clicked(self) -> None:
        """Start transcription using the PipelineWorker in the selected mode."""
        if self._pipeline_worker is not None and self._pipeline_worker.isRunning():
            return
        if self._file_list.count() == 0:
            self.log("No files to transcribe.")
            return

        # Persist the Whisper advanced-option panel on every run.
        self._save_whisper_settings()

        # V2.2 (ModularASR-Registry-Capabilities): persist the selected ASR
        # engine so it's restored on the next app launch. Done BEFORE
        # constructing the PipelineWorker so the worker uses the persisted
        # value (it reads from self._engine_combo directly below).
        try:
            self.ctx.settings.set(
                "asr_engine_id", self._engine_combo.currentData(),
            )
        except Exception:
            pass

        # Collect files from the queue.
        # Finished files are skipped, unless everything is finished: then
        # Start means "do them again" (e.g. with other options).
        ids = [self._file_list.item(i).data(Qt.UserRole)
               for i in range(self._file_list.count())]
        ids = [i for i in ids if i in self._items]
        self._run_ids = [i for i in ids if i not in self._finished_ids] or ids
        files = [self._items[i][1] for i in self._run_ids]

        if not files:
            self.log("No valid files found.")
            return

        lang_code = self._lang_combo.currentData() or "auto"
        hotwords = self._hotwords_edit.text().strip()
        mode_key = self._selected_mode
        # V2.2: read the selected ASR engine_id from the registry-populated
        # combo. Falls back to "faster_whisper" if the combo is empty.
        engine_id = self._engine_combo.currentData() or "faster_whisper"

        # Whisper + Diarization is the only mode (MOSS was removed in V2.1).
        # The advanced_options dict is always the Whisper one — the engine
        # simply reads the keys it cares about. Even if a legacy saved
        # `transcription_mode` value (e.g. "moss_e2e" or "whisper_only") was
        # restored, _restore_mode_from_settings normalizes it back to
        # DEFAULT_MODE ("whisper_diarization"), so this branch is always
        # taken at runtime.
        ws = self._collect_whisper_settings()
        advanced_options = {
            "task": ws.get("default_task", "transcribe"),
            "beam_size": ws.get("default_beam_size", 1),
            "temperature": ws.get("default_temperature", "0.0,0.2,0.4,0.6,0.8,1.0"),
            "chunk_length_s": ws.get("default_chunk_length_s", 30),
            "batch_size": ws.get("default_batch_size", 1),
            # word_timestamps is forced True — M2 word-level speaker
            # assignment REQUIRES word timestamps, regardless of the UI
            # checkbox state.
            "word_timestamps": True,
            "condition_on_prev_tokens": ws.get("default_condition_on_prev_tokens", False),
            "compression_ratio_threshold": ws.get("default_compression_ratio_threshold", 2.4),
            "no_speech_threshold": ws.get("default_no_speech_threshold", 0.6),
            "logprob_threshold": ws.get("default_logprob_threshold", -1.0),
            "max_new_tokens": ws.get("default_max_new_tokens", 224),
        }

        # V2.3 (CrisperWhisper-Integration-UI): forward the verbatim/intended
        # mode ONLY when CrisperWhisper is the selected engine. The combo is
        # hidden for faster-whisper (no mode concept) so currentData() would
        # still return "verbatim" by default — we skip setting it to keep
        # the advanced_options dict minimal for non-CrisperWhisper engines.
        # The PipelineWorker reads this and sets AsrOptions.crisperwhisper_mode;
        # the CrisperWhisper engine then reads it via getattr().
        if engine_id == "crisper_whisper":
            advanced_options["crisperwhisper_mode"] = (
                self._mode_combo.currentData() or "verbatim"
            )
            # V2.4 (Issue 4 — Fix-CW-Speakers-UI-Quality): forward the model
            # size label. The PipelineWorker passes it to EnginePool.get_asr(
            # model_size=...) which calls CrisperWhisperAsrEngine.set_model_size()
            # BEFORE load() — so the right HF repo (Large / Turbo / Medium /
            # Small) is fetched. Falls back to "large" if the combo is somehow
            # empty (defensive — the combo always has items).
            advanced_options["crisperwhisper_model_size"] = (
                self._cw_size_combo.currentData() or "large"
            )

        # Build the pipeline worker — mode drives the engine selection.
        # Pass speaker bounds if set (helps Pyannote detect more speakers)
        min_sp = self._min_speakers_spin.value() if self._min_speakers_spin.value() > 0 else None
        max_sp = self._max_speakers_spin.value() if self._max_speakers_spin.value() > 0 else None
        self._pipeline_worker = PipelineWorker(
            files,
            language=lang_code,
            mode=mode_key,
            hotwords=hotwords,
            min_speakers=min_sp,
            max_speakers=max_sp,
            engine_id=engine_id,
            advanced_options=advanced_options,
        )
        self._pipeline_worker.progress.connect(self._on_pipeline_progress)
        self._pipeline_worker.status.connect(self._on_pipeline_status)
        self._pipeline_worker.engine_status.connect(self._on_pipeline_engine_status)
        self._pipeline_worker.file_done.connect(self._on_pipeline_file_done)
        self._pipeline_worker.file_error.connect(self._on_pipeline_file_error)
        self._pipeline_worker.finished_all.connect(self._on_pipeline_all_done)

        # Track the current file being processed (for row status updates).
        self._current_pipeline_file = os.path.basename(files[0]) if files else None

        # Update UI: disable Start, enable Cancel, reset progress.
        self._total_files = len(files)
        self._done_files = 0
        self._start_btn.setEnabled(False)
        self._cancel_btn.setEnabled(True)
        self._action_progress.setVisible(True)
        self._action_progress.setValue(0)
        self._elapsed_seconds = 0.0
        self._start_elapsed_timer()
        self._action_label.setText("Loading engines…")
        self._action_label.setStyleSheet(
            "color: #10b981; font-size: 10px; font-weight: 600;"
        )

        # Mark all files as "queued" in the file list.
        for item_id in self._run_ids:
            self._set_row_status(item_id, self.ICON_QUEUED, "queued")

        mode_name = next(
            (m["name"] for m in MODE_DEFINITIONS if m["key"] == mode_key),
            mode_key,
        )
        self.log(f"▶ Start transcription — mode: {mode_name} — {len(files)} file(s)")
        self._pipeline_worker.start()

    @Slot()
    def _on_cancel_clicked(self) -> None:
        if (
            self._pipeline_worker is not None
            and self._pipeline_worker.isRunning()
        ):
            self._pipeline_worker.cancel()
            self.log("Cancel requested — finishing current file…")
        self._update_action_state()

    @Slot(str, float)
    def _on_pipeline_progress(self, stage: str, percent: float):
        self._action_progress.setValue(int(percent))
        self._action_label.setText(stage)

    @Slot(str)
    def _on_pipeline_status(self, message: str):
        """Update the action label + log + file row status so the user SEES
        the pipeline running, not just idle."""
        self.log(f"  → {message}")
        # Update the action label so the user sees what's happening.
        self._action_label.setText(message)

        # Track the current file from "Starting:" / "Loading audio:" markers.
        try:
            for fname_marker in ("Starting: ", "Loading audio: "):
                if message.startswith(fname_marker):
                    self._current_pipeline_file = message[len(fname_marker):]
                    break
        except Exception:
            pass

        # Update the current file's row status in the file list.
        try:
            if self._current_pipeline_file:
                self._set_row_status_by_filename(
                    self._current_pipeline_file,
                    self.ICON_WORKING,
                    message[:60],
                )
        except Exception:
            pass

    @Slot(dict)
    def _on_pipeline_engine_status(self, status: dict):
        """Handle engine status report from the pipeline worker.

        Shows clear warnings when engines fall back to pass-through mode,
        especially for diarization (Pyannote). If the worker captured the
        actual error, it is shown in the dialog so the user can see the
        REAL cause instead of a generic "install pyannote" message.
        """
        from PySide6.QtWidgets import QMessageBox

        # Build a status summary.
        parts = []
        speaker_error = status.get("speaker_error")
        speaker_tb = status.get("speaker_traceback")

        for engine_name, impl in status.items():
            # Skip the error/traceback keys — they're not engine impls.
            if engine_name in ("speaker_error", "speaker_traceback",
                               "asr_error", "asr_traceback"):
                continue
            if impl == "pass-through":
                if engine_name == "speaker":
                    parts.append("Speaker: ⚠️ PASS-THROUGH (no diarization)")
                elif engine_name == "vad":
                    parts.append("VAD: ⚠️ Pass-through (no speech segmentation)")
                elif engine_name == "alignment":
                    parts.append("Alignment: ⚠️ Pass-through (ASR timestamps only)")
                else:
                    parts.append(f"{engine_name}: ⚠️ Pass-through")
            else:
                parts.append(f"{engine_name}: ✅ {impl}")

        # Log the status.
        self.log("Engine status: " + " | ".join(parts))

        # Show a prominent warning dialog if diarization is not active
        # — but only once per session (not on every pipeline run), and only
        # when the user actually expected diarization (whisper_diarization
        # is now the only mode, so the check is always true at runtime — but
        # kept defensive in case the EnginePool ever normalizes a legacy
        # mode key into something else).
        if (
            status.get("speaker") == "pass-through"
            and self._selected_mode == "whisper_diarization"
        ):
            self.log(
                "⚠️ WARNING: Diarization is NOT active — all segments will show 'Speaker 1'."
            )
            if speaker_tb:
                self.log(f"[Pyannote traceback]\n{speaker_tb}")
            if not self._engine_warning_shown:
                self._engine_warning_shown = True
                if speaker_error:
                    msg = (
                        "⚠️ Pyannote diarization FAILED to load.\n\n"
                        "Speaker diarization is running in pass-through mode.\n"
                        "All segments will show 'Speaker 1' — speaker labels are NOT real.\n\n"
                        "═══════════════════════════════════════════\n"
                        "ACTUAL ERROR (from Pyannote engine):\n"
                        "═══════════════════════════════════════════\n"
                        f"{speaker_error}\n\n"
                        "═══════════════════════════════════════════\n"
                        "What to check:\n"
                        "  1. Go to Settings → Storage → HuggingFace Token\n"
                        "  2. Click 'Test Token' to verify everything works\n"
                        "  3. If Test Token says ✓ but this still fails:\n"
                        "     • The token is valid but the model can't load\n"
                        "     • Check the console (run.bat window) for full traceback\n"
                        "     • Common causes: GPU/VRAM issue, network, model download\n\n"
                        "The transcript will still be produced, but without speaker identification."
                    )
                else:
                    msg = (
                        "Speaker diarization is running in pass-through mode.\n\n"
                        "All segments will show 'Speaker 1' — speaker labels are NOT real.\n\n"
                        "To enable real diarization:\n"
                        "1. Register at huggingface.co (free)\n"
                        "2. Create an access token: Settings → HF Token\n"
                        "3. Click 'Test Token' to verify it works\n"
                        "4. Accept model conditions at:\n"
                        "   huggingface.co/pyannote/speaker-diarization-3.1\n\n"
                        "The transcript will still be produced, but without speaker identification."
                    )
                QMessageBox.warning(self, "⚠️ Diarization Not Active", msg)

    @Slot(str, str, list, dict)
    def _on_pipeline_file_done(
        self, filename: str, text: str, segments: list, stats: dict
    ):
        """Handle a completed file from the pipeline."""
        self._done_files += 1

        # Mark the file row as done in the file list.
        done_suffix = (
            f"done ({stats.get('chars', 0)} chars, "
            f"{stats.get('processing_seconds', 0):.1f}s)"
        )
        self._set_row_status_by_filename(filename, self.ICON_DONE, done_suffix)

        # Generate an item_id for this result.
        item_id = str(uuid.uuid4())

        # Store in results_store so the selector can find it.
        self._results_store[item_id] = (filename, text, segments, stats)
        self._stats_per_item[item_id] = stats

        # Add to the results selector dropdown.
        self._result_selector.blockSignals(True)
        self._result_selector.addItem(filename, item_id)
        self._result_selector.setCurrentIndex(self._result_selector.count() - 1)
        self._result_selector.blockSignals(False)

        # Reset speaker renames — names are per-file (each new pipeline
        # completion switches to a fresh result). The Speakers tab is
        # repopulated by _show_result with empty LineEdits.
        self._speaker_names.clear()

        # Show the result in the UI.
        self._show_result(item_id, text, segments, stats)

        # Add to history.
        entry = HistoryEntry(
            id=str(uuid.uuid4()),
            timestamp=time.time(),
            filename=filename,
            file_path=stats.get("file_path", ""),
            model_id=stats.get("engine", "pipeline"),
            model_name=stats.get("model_name", "Pipeline"),
            language=stats.get("language", "auto"),
            task=stats.get("task", "transcribe"),
            text=text,
            segments=segments,
            duration_seconds=float(stats.get("duration_seconds", 0.0)),
            processing_seconds=float(stats.get("processing_seconds", 0.0)),
            chars=int(stats.get("chars", 0)),
            engine=stats.get("engine", "pipeline"),
        )
        self.ctx.history_store.add(entry)
        self.ctx.set_last_transcript(text, segments, filename)

        # Log stage timings.
        timings = stats.get("stage_timings", {})
        if timings:
            timing_str = ", ".join(f"{k}: {v}s" for k, v in timings.items())
            self.log(f"  Timings: {timing_str}")

        self.log(
            f"✅ {filename}: {stats.get('chars', 0)} chars in "
            f"{stats.get('processing_seconds', 0):.1f}s"
        )

    @Slot(str, str)
    def _on_pipeline_file_error(self, filename: str, error: str):
        # Mark the file row as error in the file list.
        self._set_row_status_by_filename(
            filename, self.ICON_ERROR,
            error if error == "cancelled" else f"error: {error[:50]}"
        )
        self.log(f"❌ {filename}: {error}")
        self._action_label.setText(f"❌ {filename}: error")
        self._action_label.setStyleSheet(
            "color: #ef4444; font-size: 10px; font-weight: 600;"
        )

    @Slot()
    def _on_pipeline_all_done(self):
        self._stop_elapsed_timer()
        self._start_btn.setEnabled(self._file_list.count() > 0)
        self._cancel_btn.setEnabled(False)
        self._action_label.setText(
            f"Completed — {self._done_files}/{self._total_files} file(s) processed."
        )
        complete = self._done_files == self._total_files
        color = "#10b981" if complete else "#f59e0b"
        self._action_label.setStyleSheet(
            f"color: {color}; font-size: 10px; font-weight: 600;"
        )
        self._action_progress.setValue(100 if complete else 0)
        self.log("▶ Transcription finished.")

    @Slot(int)
    def _on_result_selected(self, index: int) -> None:
        """When the user picks a file from the results dropdown, show its result."""
        if index < 0:
            return
        item_id = self._result_selector.itemData(index)
        if not item_id or item_id not in self._results_store:
            return
        # Reset speaker renames — names are per-file. The Speakers tab is
        # repopulated by _show_result with empty LineEdits for the new file.
        self._speaker_names.clear()
        filename, text, segments, stats = self._results_store[item_id]
        self._show_result(item_id, text, segments, stats)

    # ============================================================ RESULTS
    def _build_results_card(self) -> None:
        group = QGroupBox("Results")
        group.setStyleSheet(self._group_style())
        layout = QVBoxLayout(group)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(8)

        # --- File selector: switch between results for different files ---
        selector_row = QHBoxLayout()
        selector_label = QLabel("View result for:")
        selector_row.addWidget(selector_label)
        self._result_selector = QComboBox()
        self._result_selector.setToolTip(
            "Select a file to view its transcription result.\n"
            "The latest result is shown by default."
        )
        self._result_selector.currentIndexChanged.connect(self._on_result_selected)
        selector_row.addWidget(self._result_selector, 1)
        layout.addLayout(selector_row)

        self._tabs = QTabWidget()
        # Transcript tab
        self._transcript_edit = QTextEdit()
        self._transcript_edit.setReadOnly(True)
        self._transcript_edit.setStyleSheet(
            "QTextEdit { background-color: #0d1117; color: #e6edf3;"
            " border: 1px solid #21262d; border-radius: 6px; padding: 8px; }"
        )
        self._tabs.addTab(self._transcript_edit, "Transcript")

        # Segments tab
        self._segments_table = QTableWidget(0, 4)
        self._segments_table.setHorizontalHeaderLabels(
            ["Start", "End", "Speaker", "Text"]
        )
        self._segments_table.horizontalHeader().setStretchLastSection(True)
        self._segments_table.verticalHeader().setVisible(False)
        self._segments_table.setStyleSheet(
            "QTableWidget { background-color: #0d1117; color: #e6edf3;"
            " gridline-color: #21262d; border: 1px solid #21262d;"
            " border-radius: 6px; }"
            "QHeaderView::section { background-color: #161b22; color: #8b949e;"
            " padding: 6px; border: none; }"
        )
        self._tabs.addTab(self._segments_table, "Segments")

        # Speakers tab — rename + color-code each detected speaker.
        self._speakers_tab = self._build_speakers_tab()
        self._tabs.addTab(self._speakers_tab, "Speakers")

        # Statistics tab
        self._stats_widget = QWidget()
        stats_layout = QGridLayout(self._stats_widget)
        stats_layout.setContentsMargins(8, 8, 8, 8)
        stats_layout.setSpacing(6)
        self._stats_labels: dict[str, QLabel] = {}
        for row, key in enumerate([
            ("filename", "File"),
            ("model_name", "Model"),
            ("engine", "Engine"),
            ("mode", "Mode"),
            ("language", "Language"),
            ("task", "Task"),
            ("words", "Words"),
            ("chars", "Characters"),
            ("segments", "Segments"),
            ("duration_seconds", "Audio duration (s)"),
            ("processing_seconds", "Processing time (s)"),
            ("rtf", "Real-time factor"),
        ]):
            k, label = key
            stats_layout.addWidget(QLabel(label + ":"), row, 0)
            val = QLabel("—")
            val.setStyleSheet("color: #e6edf3; font-weight: 600;")
            stats_layout.addWidget(val, row, 1)
            self._stats_labels[k] = val
        stats_layout.setColumnStretch(1, 1)
        stats_layout.setRowStretch(len(self._stats_labels) + 1, 1)
        self._tabs.addTab(self._stats_widget, "Statistics")

        layout.addWidget(self._tabs, 1)

        # Export buttons
        export_row = QHBoxLayout()
        export_row.setSpacing(4)
        b_txt = QPushButton("TXT")
        b_txt.clicked.connect(lambda: self._export_current("txt"))
        b_srt = QPushButton("SRT")
        b_srt.clicked.connect(lambda: self._export_current("srt"))
        b_vtt = QPushButton("VTT")
        b_vtt.clicked.connect(lambda: self._export_current("vtt"))
        b_json = QPushButton("JSON")
        b_json.clicked.connect(lambda: self._export_current("json"))
        b_csv = QPushButton("CSV")
        b_csv.clicked.connect(lambda: self._export_current("csv"))
        b_md = QPushButton("MD")
        b_md.clicked.connect(lambda: self._export_current("md"))
        b_docx = QPushButton("DOCX")
        b_docx.clicked.connect(lambda: self._export_current("docx"))
        b_copy = QPushButton("Copy")
        b_copy.clicked.connect(self._copy_transcript)
        for b in (b_txt, b_srt, b_vtt, b_json, b_csv, b_md, b_docx, b_copy):
            b.setCursor(Qt.PointingHandCursor)
            b.setObjectName("export_btn")
            export_row.addWidget(b)
        export_row.addStretch()
        layout.addLayout(export_row)

        self._container_layout.addWidget(group)

    def _show_result(self, item_id: str, text: str, segments: list, stats: dict) -> None:
        self._current_result_item = item_id

        # If segments is empty but text contains a legacy [S01]-style
        # structured format (produced by the now-removed MOSS engine), try
        # to parse segments from the text. Kept for backwards-compat so old
        # saved transcripts still render correctly.
        if not segments and text:
            parsed_segs = _parse_segments_from_text(text)
            if parsed_segs:
                segments = parsed_segs

        # Extract unique speakers (preserving first-seen order) — used for
        # color-coding the Segments table Speaker column and populating the
        # Speakers tab. None / "—" speakers are excluded.
        unique_speakers: list[str] = []
        seen: set[str] = set()
        for seg in segments:
            sp = seg.get("speaker")
            if sp and sp != "—" and sp not in seen:
                unique_speakers.append(sp)
                seen.add(sp)
        speaker_to_index = {sp: idx for idx, sp in enumerate(unique_speakers)}

        # Transcript — prefix each speaker turn with their (renamed) name,
        # color-coded via inline HTML spans so each speaker's turns share the
        # same color as their Segments-table cell. Falls back to plain text
        # when there are no segments.
        if segments:
            parts: list[str] = []
            for seg in segments:
                seg_text = (seg.get("text") or "").strip()
                if not seg_text:
                    continue
                seg_text_escaped = (
                    seg_text.replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )
                sp = seg.get("speaker")
                if sp:
                    disp = self._display_speaker(sp)
                    disp_escaped = (
                        disp.replace("&", "&amp;")
                        .replace("<", "&lt;")
                        .replace(">", "&gt;")
                    )
                    idx = speaker_to_index.get(sp, 0)
                    color = self._speaker_color(sp, idx)
                    parts.append(
                        f'<span style="color: {color}; font-weight: 600;">'
                        f'[{disp_escaped}]</span> {seg_text_escaped}'
                    )
                else:
                    parts.append(seg_text_escaped)
            display_html = " ".join(parts).strip()
            if display_html:
                self._transcript_edit.setHtml(display_html)
            else:
                self._transcript_edit.setPlainText(text)
        else:
            self._transcript_edit.setPlainText(text)

        # Segments table — color-code the Speaker column via cell foreground.
        self._segments_table.setRowCount(len(segments))
        for i, seg in enumerate(segments):
            start = seg.get("start", 0.0)
            end = seg.get("end", 0.0)
            speaker_orig = seg.get("speaker")
            seg_text = seg.get("text", "")

            self._segments_table.setItem(i, 0, QTableWidgetItem(_fmt_ts(start)))
            self._segments_table.setItem(i, 1, QTableWidgetItem(_fmt_ts(end)))

            if speaker_orig:
                speaker_item = QTableWidgetItem(self._display_speaker(speaker_orig))
                idx = speaker_to_index.get(speaker_orig, 0)
                color = self._speaker_color(speaker_orig, idx)
                # Subtle: just the text color, not a full background fill.
                speaker_item.setForeground(QBrush(QColor(color)))
            else:
                speaker_item = QTableWidgetItem("—")
            self._segments_table.setItem(i, 2, speaker_item)

            self._segments_table.setItem(i, 3, QTableWidgetItem(seg_text))

        # Populate the Speakers tab with rename UI per unique speaker.
        self._populate_speakers_tab(segments, unique_speakers)

        # Stats
        for k, lbl in self._stats_labels.items():
            v = stats.get(k, "—")
            if k == "rtf":
                lbl.setText(f"{float(v):.2f}×" if isinstance(v, (int, float)) else str(v))
            elif k in ("duration_seconds", "processing_seconds"):
                try:
                    lbl.setText(f"{float(v):.2f}")
                except (TypeError, ValueError):
                    lbl.setText(str(v))
            else:
                lbl.setText(str(v) if v is not None else "—")

    @Slot()
    def _copy_transcript(self) -> None:
        text = self._transcript_edit.toPlainText()
        if not text:
            return
        try:
            QApplication.clipboard().setText(text)
        except Exception as exc:
            self.log(f"Clipboard copy failed: {exc}")
            return
        self.log("Transcript copied to clipboard.")

    # ============================================================ SPEAKERS TAB
    def _build_speakers_tab(self) -> QWidget:
        """Build the Speakers tab: rename + color-code each detected speaker.

        Static structure (header, rows container, no-speakers message, Apply
        button) is created here. The per-speaker rows are populated by
        ``_populate_speakers_tab`` whenever a result is shown.
        """
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QLabel(
            "Detected speakers. Type a custom name for each (e.g. \u201cTomi\u201d) "
            "and click Apply Names. Names are applied to the Transcript tab, "
            "the Segments table, and all exports."
        )
        header.setWordWrap(True)
        header.setStyleSheet("color: #8b949e; font-size: 11px;")
        layout.addWidget(header)

        # Dynamic rows container — populated by _populate_speakers_tab.
        self._speakers_rows_layout = QVBoxLayout()
        self._speakers_rows_layout.setSpacing(6)
        layout.addLayout(self._speakers_rows_layout)

        # No-speakers message (shown for live-mode transcripts where
        # speaker=None for every segment).
        self._speakers_no_speakers_label = QLabel(
            "No speakers detected in this transcript."
        )
        self._speakers_no_speakers_label.setStyleSheet(
            "color: #8b949e; font-style: italic; padding: 12px;"
        )
        self._speakers_no_speakers_label.setWordWrap(True)
        self._speakers_no_speakers_label.setVisible(False)
        layout.addWidget(self._speakers_no_speakers_label)

        # Apply Names button — same outlined style as the export buttons.
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self._apply_speakers_btn = QPushButton("Apply Names")
        self._apply_speakers_btn.setCursor(Qt.PointingHandCursor)
        self._apply_speakers_btn.setObjectName("export_btn")
        self._apply_speakers_btn.setEnabled(False)
        self._apply_speakers_btn.clicked.connect(self._apply_speaker_names)
        btn_row.addWidget(self._apply_speakers_btn)
        layout.addLayout(btn_row)

        layout.addStretch()

        # Map: original speaker label → QLineEdit for the custom name.
        # Populated by _populate_speakers_tab; read by _auto_apply_speaker_names.
        self._speakers_inputs: dict[str, QLineEdit] = {}
        return widget

    def _populate_speakers_tab(
        self,
        segments: list,
        unique_speakers: Optional[list[str]] = None,
    ) -> None:
        """Populate the Speakers tab from the given segments.

        For each unique speaker: color swatch + original label + QLineEdit
        (pre-filled with the current rename if one exists) + segment count +
        word count. If there are no speakers, shows the no-speakers message
        and disables the Apply button.

        Args:
            segments: The segment dicts currently being displayed.
            unique_speakers: Optional pre-extracted ordered list of unique
                speaker labels (avoids recomputation when the caller already
                has it from ``_show_result``).
        """
        # Clear existing rows + input map. Each row is wrapped in a
        # QWidget (its own QHBoxLayout) so cleanup is a single deleteLater
        # per row — no nested-layout takeAt dance needed.
        self._speakers_inputs.clear()
        while self._speakers_rows_layout.count():
            item = self._speakers_rows_layout.takeAt(0)
            if item is None:
                continue
            w = item.widget()
            if w is not None:
                w.deleteLater()

        # Extract unique speakers if not provided.
        if unique_speakers is None:
            unique_speakers = []
            seen: set[str] = set()
            for seg in segments:
                sp = seg.get("speaker")
                if sp and sp != "—" and sp not in seen:
                    unique_speakers.append(sp)
                    seen.add(sp)

        if not unique_speakers:
            self._speakers_no_speakers_label.setVisible(True)
            self._apply_speakers_btn.setEnabled(False)
            return

        self._speakers_no_speakers_label.setVisible(False)
        self._apply_speakers_btn.setEnabled(True)

        # Per-speaker row: [swatch] [original label] [QLineEdit] [counts].
        # Wrapped in a QWidget so the row can be deleted as a unit on
        # re-population (single deleteLater call).
        for idx, sp in enumerate(unique_speakers):
            color = self._speaker_color(sp, idx)
            seg_count = 0
            word_count = 0
            for s in segments:
                if s.get("speaker") != sp:
                    continue
                seg_count += 1
                words = s.get("words")
                if isinstance(words, list) and words:
                    word_count += len(words)
                else:
                    txt = s.get("text") or ""
                    word_count += len(txt.split())

            row_widget = QWidget()
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)

            swatch = QLabel("\u25cf")  # ● filled circle
            swatch.setStyleSheet(
                f"color: {color}; font-size: 18px; font-weight: bold;"
            )
            swatch.setFixedWidth(22)
            swatch.setAlignment(Qt.AlignCenter)
            swatch.setToolTip(f"Color: {color}")
            row.addWidget(swatch)

            orig_label = QLabel(sp)
            orig_label.setStyleSheet(
                "color: #8b949e; font-family: 'JetBrains Mono', 'Cascadia Code', monospace;"
            )
            orig_label.setMinimumWidth(90)
            row.addWidget(orig_label)

            edit = QLineEdit()
            edit.setPlaceholderText(sp)
            # Pre-fill with existing rename (if any) — preserves user input
            # across re-renders triggered by Apply Names.
            edit.setText(self._speaker_names.get(sp, ""))
            edit.setStyleSheet(
                "QLineEdit { background-color: #0d1117; color: #e6edf3;"
                " border: 1px solid #30363d; border-radius: 4px; padding: 4px 8px; }"
                "QLineEdit:focus { border-color: #10b981; }"
            )
            edit.setMinimumWidth(140)
            row.addWidget(edit, 1)
            self._speakers_inputs[sp] = edit

            count_lbl = QLabel(f"{seg_count} seg \u00b7 {word_count} words")
            count_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
            count_lbl.setMinimumWidth(110)
            row.addWidget(count_lbl)

            self._speakers_rows_layout.addWidget(row_widget)

    def _display_speaker(self, original: Optional[str]) -> Optional[str]:
        """Return the renamed speaker if one is set, else the original.

        Used everywhere a speaker label is rendered for display or export:
        Transcript tab, Segments table, and ``_export_current``.
        """
        if not original:
            return original
        renamed = self._speaker_names.get(original)
        if renamed and renamed.strip():
            return renamed.strip()
        return original

    @staticmethod
    def _speaker_color(original: Optional[str], fallback_index: int) -> str:
        """Color for a speaker label.

        Parses ``Speaker N`` (1-indexed) → ``SPEAKER_COLORS[(N-1) % len]``.
        Non-conforming labels (or None) fall back to enumeration index.
        """
        if original:
            m = re.match(r"^Speaker\s+(\d+)$", original)
            if m:
                n = int(m.group(1))
                return SPEAKER_COLORS[(n - 1) % len(SPEAKER_COLORS)]
        return SPEAKER_COLORS[fallback_index % len(SPEAKER_COLORS)]

    def _auto_apply_speaker_names(self) -> None:
        """Read all QLineEdit values into ``self._speaker_names`` (no re-render).

        Called by ``_export_current`` so the user does NOT have to click
        Apply Names before exporting — the latest typed values are picked
        up automatically.
        """
        for sp, edit in self._speakers_inputs.items():
            text = edit.text().strip()
            if text:
                self._speaker_names[sp] = text
            else:
                # Remove any stale rename so the original label shows through.
                self._speaker_names.pop(sp, None)

    @Slot()
    def _apply_speaker_names(self) -> None:
        """Apply button handler — read LineEdits, then re-render the result.

        Re-renders the Transcript + Segments table with the new speaker
        names. The Speakers tab itself is also rebuilt, but the LineEdit
        values are preserved via ``self._speaker_names`` (which was just
        updated by ``_auto_apply_speaker_names``).
        """
        self._auto_apply_speaker_names()

        if not self._current_result_item:
            return
        if self._current_result_item not in self._results_store:
            return

        filename, text, segments, stats = self._results_store[self._current_result_item]
        self._show_result(self._current_result_item, text, segments, stats)
        self.log("Speaker names applied.")

        # Update ctx with the renamed segments so the Export page uses them
        # (the Export page reads ctx.last_transcript / ctx.last_segments,
        # which otherwise contain the ORIGINAL speaker labels — "Speaker 1"
        # instead of the user-typed "Tomi").
        try:
            renamed_segments = [
                {
                    **seg,
                    "speaker": (
                        self._display_speaker(seg.get("speaker"))
                        if seg.get("speaker") else seg.get("speaker")
                    ),
                }
                for seg in segments
            ]
            self.ctx.set_last_transcript(text, renamed_segments, filename)
        except Exception:
            pass

    def _export_current(self, fmt: str) -> None:
        if self._current_result_item is None:
            self.log("Nothing to export yet.")
            return
        # M1: Read segments from self._results_store (has full data:
        # words, language, confidence) instead of the QTableWidget (which
        # only has the 4 display columns: start, end, speaker, text).
        # This way the exported JSON/CSV/etc. retains word-level timestamps
        # and per-segment confidence from the ASR engine.
        if self._current_result_item not in self._results_store:
            self.log("Result not found in store — cannot export.")
            return

        # Auto-apply speaker renames from the Speakers tab LineEdits so the
        # user does NOT have to click "Apply Names" before exporting — the
        # latest typed values are picked up automatically.
        self._auto_apply_speaker_names()

        filename, text, segments, stats = self._results_store[self._current_result_item]
        if not segments:
            # Fallback: reconstruct a single segment from the displayed text.
            # (Happens for legacy MOSS-mode transcripts where the structured
            # text came from parsing [S01] markers rather than segment dicts.)
            segments = [{
                "start": 0.0,
                "end": 0.0,
                "text": text,
                "speaker": None,
                "words": [],
                "language": None,
                "confidence": None,
            }]

        # Apply speaker renames to the segments destined for export so the
        # TXT/SRT/VTT/JSON/CSV/MD/DOCX outputs all use the renamed labels
        # (e.g. "Tomi" instead of "Speaker 1"). Words/etc. are preserved
        # untouched via dict spread — only the "speaker" key is rewritten.
        segments = [
            {
                **seg,
                "speaker": (
                    self._display_speaker(seg.get("speaker"))
                    if seg.get("speaker") else seg.get("speaker")
                ),
            }
            for seg in segments
        ]

        # Update ctx with the renamed segments so the standalone Export
        # page (which reads ctx.last_transcript / ctx.last_segments) also
        # sees the renamed speaker labels if the user exports from there
        # later. Without this, the Export page would still show the
        # ORIGINAL "Speaker 1" labels.
        try:
            self.ctx.set_last_transcript(text, segments, filename)
        except Exception:
            pass

        # Rebuild the full_text passed to the exporter so TXT (which uses
        # full_text when non-empty) and JSON's "text" field also reflect
        # the renamed speaker prefixes — matches the displayed Transcript.
        if segments:
            parts = []
            for seg in segments:
                seg_text = (seg.get("text") or "").strip()
                if not seg_text:
                    continue
                sp = seg.get("speaker")
                if sp:
                    parts.append(f"[{sp}] {seg_text}")
                else:
                    parts.append(seg_text)
            export_text = " ".join(parts).strip() or text
        else:
            export_text = text

        base, _ = os.path.splitext(filename)
        default = f"{base}.{fmt}"
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export {fmt.upper()}", default, f"{fmt.upper()} (*.{fmt})"
        )
        if not path:
            return
        try:
            # Use the Export Engine for all formats.
            from ...pipeline.adapters.export_engine import MultiFormatExportEngine
            from ...pipeline.types import TranscriptSegment

            # Convert dict segments to TranscriptSegment objects, preserving
            # ALL fields (words, language, confidence) — not just the 4
            # columns shown in the QTableWidget.
            ts_segments = []
            for seg in segments:
                speaker = seg.get("speaker")
                if speaker == "—":
                    speaker = None
                ts_segments.append(TranscriptSegment(
                    text=seg.get("text", ""),
                    start=float(seg.get("start", 0.0) or 0.0),
                    end=float(seg.get("end", 0.0) or 0.0),
                    speaker=speaker,
                    words=seg.get("words") or [],
                    language=seg.get("language"),
                    confidence=seg.get("confidence"),
                ))

            exporter = MultiFormatExportEngine()
            content = exporter.export(ts_segments, export_text, fmt)

            # DOCX returns a file path (binary format), not string content.
            if fmt == "docx":
                # content is a temp file path — copy it to the destination.
                import shutil
                shutil.copy2(content, path)
                try:
                    os.unlink(content)  # Clean up temp file.
                except Exception:
                    pass
            else:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(content)

            self.log(f"Exported {fmt.upper()} → {path}")
        except Exception as exc:
            self.log(f"Export failed: {exc}")

    # ============================================================ ELAPSED
    def _start_elapsed_timer(self) -> None:
        if self._elapsed_timer is None:
            self._elapsed_timer = QTimer(self)
            self._elapsed_timer.timeout.connect(self._tick_elapsed)
        self._elapsed_start = time.time()  # CRITICAL: set the start time
        self._elapsed_seconds = 0.0
        self._elapsed_label.setText("00:00")
        self._elapsed_timer.start(1000)
        # Start the waveform indicator.
        self._processing_indicator.start()

    def _stop_elapsed_timer(self) -> None:
        if self._elapsed_timer is not None:
            self._elapsed_timer.stop()
        # Stop the waveform indicator.
        self._processing_indicator.stop()

    @Slot()
    def _tick_elapsed(self) -> None:
        self._elapsed_seconds = time.time() - self._elapsed_start
        m = int(self._elapsed_seconds // 60)
        s = int(self._elapsed_seconds % 60)
        self._elapsed_label.setText(f"{m:02d}:{s:02d}")

    # ============================================================ Refresh
    def refresh(self) -> None:
        self._populate_language_combo()
        self._refresh_mode_visibility()
        self._update_action_state()

    # ============================================================ Styling
    @staticmethod
    def _group_style() -> str:
        return (
            """
            QGroupBox {
                color: #e6edf3; font-size: 10px; font-weight: 700;
                border: 1px solid #30363d; border-radius: 10px;
                margin-top: 14px; padding-top: 10px;
                background-color: #0d1117;
            }
            QGroupBox::title {
                subcontrol-origin: margin; subcontrol-position: top left;
                padding: 2px 10px; color: #10b981;
            }
            """
        )

    @staticmethod
    def _button_style() -> str:
        return (
            """
            QPushButton {
                background-color: #21262d; color: #e6edf3;
                border: 1px solid #30363d; border-radius: 6px;
                padding: 8px 14px; font-weight: 600;
            }
            QPushButton:hover { background-color: #30363d; border-color: #10b981; }
            QPushButton:pressed { background-color: #1c232c; }
            QPushButton:disabled { color: #4b5563; background-color: #161b22; }
            """
        )


# --------------------------------------------------------------------------
# Drop zone widget
# --------------------------------------------------------------------------

class _DropZone(QFrame):
    """A drag-and-drop target. Emits ``files_dropped(list[str])``.

    Click-to-browse is DISABLED — use the Browse Files button instead.
    """

    files_dropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setObjectName("dropZone")
        self.setStyleSheet(
            """
            QFrame#dropZone {
                background-color: #0d1117;
                border: 2px dashed #30363d;
                border-radius: 10px;
            }
            QFrame#dropZone:hover {
                border-color: #10b981;
                background-color: #11161d;
            }
            QLabel#dzTitle { color: #e6edf3; font-size: 12px; font-weight: 700; }
            QLabel#dzSub { color: #8b949e; font-size: 10px; }
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(2)

        title = QLabel("Drop audio / video files here")
        title.setObjectName("dzTitle")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        sub = QLabel(
            "Supports " + ", ".join(sorted(ALL_SUPPORTED_FORMATS)) +
            "  -  video is auto-extracted via FFmpeg"
        )
        sub.setObjectName("dzSub")
        sub.setAlignment(Qt.AlignCenter)
        sub.setWordWrap(True)
        layout.addWidget(sub)
        layout.addStretch()

    # ----- Drag & drop only (no click handler) -----
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        paths: list[str] = []
        for url in event.mimeData().urls():
            p = url.toLocalFile()
            if p:
                paths.append(p)
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            event.ignore()


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------

def _parse_segments_from_text(text: str) -> list:
    """Parse legacy structured transcript text into segment dicts.

    Handles the [S01] / [S01] [00:00:00-00:05:00] format previously produced
    by the MOSS engine (removed in V2.1). Kept so old saved transcripts still
    render correctly when loaded from history.

    Two formats:
    1. [S01] [00:00:00-00:05:00] text (with timestamps)
    2. [S01] text (speaker only, no timestamps)
    """
    import re
    segments = []

    # Try with timestamps first.
    pattern_ts = r'\[S(\d+)\]\s*\[([0-9:.]+)-([0-9:.]+)\]\s*(.*?)(?=\[S\d+\]|\Z)'
    matches = re.findall(pattern_ts, text, re.DOTALL)
    if matches:
        for match in matches:
            speaker_num, start_str, end_str, seg_text = (
                match[0], match[1], match[2], match[3].strip()
            )
            if seg_text:
                segments.append({
                    "start": _parse_ts_str(start_str),
                    "end": _parse_ts_str(end_str),
                    "text": seg_text,
                    "speaker": f"Speaker {int(speaker_num)}",
                })
        return segments

    # Try without timestamps (speaker only).
    pattern_no_ts = r'\[S(\d+)\]\s*(.*?)(?=\[S\d+\]|\Z)'
    matches = re.findall(pattern_no_ts, text, re.DOTALL)
    if matches:
        for j, match in enumerate(matches):
            speaker_num, seg_text = match[0], match[1].strip()
            if seg_text:
                segments.append({
                    "start": float(j),  # placeholder
                    "end": float(j + 1),
                    "text": seg_text,
                    "speaker": f"Speaker {int(speaker_num)}",
                })
        return segments

    return segments


def _parse_ts_str(ts_str: str) -> float:
    """Parse a timestamp string (HH:MM:SS, MM:SS, or SS.mmm) to seconds."""
    ts_str = ts_str.strip()
    parts = ts_str.split(":")
    try:
        if len(parts) == 3:
            h, m, s = parts
            return float(h) * 3600 + float(m) * 60 + float(s)
        elif len(parts) == 2:
            m, s = parts
            return float(m) * 60 + float(s)
        else:
            return float(ts_str)
    except (ValueError, IndexError):
        return 0.0


def _fmt_ts(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS.mmm`` for display."""
    try:
        s = float(seconds)
    except (TypeError, ValueError):
        return "00:00:00.000"
    if s < 0:
        s = 0.0
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:06.3f}"


def _parse_ts(text: str) -> float:
    """Inverse of ``_fmt_ts`` — best-effort."""
    try:
        parts = text.strip().split(":")
        if len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + float(s)
        if len(parts) == 2:
            m, s = parts
            return int(m) * 60 + float(s)
        return float(text)
    except Exception:
        return 0.0

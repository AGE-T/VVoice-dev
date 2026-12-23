"""
VibeVoice Studio — History Page

Browse, search, re-open, duplicate, delete, and re-export past transcriptions.

History is persisted by `HistoryStore` (`store/history.py`). This page just
presents it: a search box + table up top, and a detail panel with action
buttons below. An empty-state label is shown when there is no history.
"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QTextEdit,
    QVBoxLayout, QWidget,
)

from .base_page import BasePage
from ...store.history import HistoryEntry


_COLUMNS = ["Date", "Filename", "Model", "Language", "Task", "Chars"]


class HistoryPage(BasePage):
    """Past transcription jobs — search, re-open, duplicate, delete."""

    def __init__(self, ctx):
        super().__init__(ctx, "Transcription History",
                         "Past transcription jobs — search, re-open, duplicate, delete")

        # ---- Toolbar -------------------------------------------------------
        toolbar = QHBoxLayout()
        self._search = QLineEdit()
        self._search.setPlaceholderText("🔍  Search by filename, content, or model…")
        self._search.textChanged.connect(self._on_search)
        toolbar.addWidget(self._search, 1)

        self._refresh_btn = QPushButton("🔄  Refresh")
        self._refresh_btn.setCursor(Qt.PointingHandCursor)
        self._refresh_btn.clicked.connect(self.refresh)
        toolbar.addWidget(self._refresh_btn)

        self._clear_btn = QPushButton("🗑  Clear All")
        self._clear_btn.setCursor(Qt.PointingHandCursor)
        self._clear_btn.clicked.connect(self._on_clear_all)
        toolbar.addWidget(self._clear_btn)
        self.content_layout.addLayout(toolbar)

        # ---- Splitter: table | detail panel -------------------------------
        splitter = QSplitter(Qt.Vertical)
        self.content_layout.addWidget(splitter, 1)

        # Table
        self._table = QTableWidget(0, len(_COLUMNS))
        self._table.setHorizontalHeaderLabels(_COLUMNS)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._table.itemSelectionChanged.connect(self._on_select)
        splitter.addWidget(self._table)

        # Detail panel
        detail = QWidget()
        detail_layout = QVBoxLayout(detail)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        detail_layout.setSpacing(8)

        # Action row
        actions = QHBoxLayout()
        self._reopen_btn = QPushButton("📂  Re-open in Transcription")
        self._reopen_btn.setCursor(Qt.PointingHandCursor)
        self._reopen_btn.clicked.connect(self._on_reopen)
        actions.addWidget(self._reopen_btn)
        self._dup_btn = QPushButton("📑  Duplicate")
        self._dup_btn.setCursor(Qt.PointingHandCursor)
        self._dup_btn.clicked.connect(self._on_duplicate)
        actions.addWidget(self._dup_btn)
        self._del_btn = QPushButton("🗑  Delete")
        self._del_btn.setCursor(Qt.PointingHandCursor)
        self._del_btn.clicked.connect(self._on_delete)
        actions.addWidget(self._del_btn)
        self._export_btn = QPushButton("📄  Export Again")
        self._export_btn.setCursor(Qt.PointingHandCursor)
        self._export_btn.clicked.connect(self._on_export_again)
        actions.addWidget(self._export_btn)
        actions.addStretch()
        detail_layout.addLayout(actions)

        # Meta line
        self._detail_meta = QLabel("Select an entry to view details.")
        self._detail_meta.setWordWrap(True)
        self._detail_meta.setStyleSheet("color: #6b7280; padding: 4px 0;")
        detail_layout.addWidget(self._detail_meta)

        # Waveform (replayable — shows the recorded audio's waveform with
        # speaker region markers if the session was a Live recording).
        # Hidden by default; shown only when the history entry has waveform_data.
        from ..audio_imports import get_waveform_widget
        WaveformWidget = get_waveform_widget()
        if WaveformWidget is not None:
            self._waveform_widget = WaveformWidget(color="#10b981")
            self._waveform_widget.setMinimumHeight(60)
            self._waveform_widget.setMaximumHeight(80)
            self._waveform_widget.setVisible(False)  # hidden until a session with waveform is selected
            detail_layout.addWidget(self._waveform_widget)
            
            # Play/Stop buttons for playback
            wf_btn_row = QHBoxLayout()
            self._hist_play_btn = QPushButton("▶ Play")
            self._hist_play_btn.setMinimumHeight(28)
            self._hist_play_btn.setEnabled(False)
            self._hist_play_btn.setStyleSheet("""
                QPushButton {
                    background-color: #10b981; color: #0d1117;
                    border: none; border-radius: 5px;
                    padding: 3px 12px; font-weight: 600; font-size: 10px;
                }
                QPushButton:disabled { background-color: #1f2937; color: #4b5563; }
            """)
            self._hist_play_btn.clicked.connect(self._on_hist_play_clicked)
            wf_btn_row.addWidget(self._hist_play_btn)
            
            self._hist_stop_btn = QPushButton("⏹ Stop")
            self._hist_stop_btn.setMinimumHeight(28)
            self._hist_stop_btn.setEnabled(False)
            self._hist_stop_btn.setStyleSheet("""
                QPushButton {
                    background-color: #21262d; color: #e6edf3;
                    border: none; border-radius: 5px;
                    padding: 3px 12px; font-weight: 600; font-size: 10px;
                }
                QPushButton:disabled { background-color: #1f2937; color: #4b5563; }
            """)
            self._hist_stop_btn.clicked.connect(self._on_hist_stop_clicked)
            wf_btn_row.addWidget(self._hist_stop_btn)
            wf_btn_row.addStretch()
            detail_layout.addLayout(wf_btn_row)
        else:
            self._waveform_widget = None
            self._hist_play_btn = None
            self._hist_stop_btn = None

        # Transcript
        self._detail_text = QTextEdit()
        self._detail_text.setReadOnly(True)
        self._detail_text.setStyleSheet(
            "background-color: #161b22; color: #c9d1d9; "
            "font-family: 'Cascadia Code','Consolas',monospace; font-size: 10px;"
        )
        self._detail_text.setMinimumHeight(160)
        detail_layout.addWidget(self._detail_text, 2)

        # Segments
        self._segments_text = QTextEdit()
        self._segments_text.setReadOnly(True)
        self._segments_text.setStyleSheet(
            "background-color: #161b22; color: #8b949e; "
            "font-family: 'Cascadia Code','Consolas',monospace; font-size: 10px;"
        )
        self._segments_text.setMinimumHeight(120)
        detail_layout.addWidget(self._segments_text, 1)

        splitter.addWidget(detail)
        splitter.setSizes([260, 400])

        # ---- Empty state ---------------------------------------------------
        self._empty = QLabel(
            "🕐  No transcription history yet.\n\n"
            "Run a transcription to see entries here."
        )
        self._empty.setAlignment(Qt.AlignCenter)
        self._empty.setStyleSheet("color: #6b7280; font-size: 13px; padding: 60px;")
        self._empty.setVisible(False)
        self.content_layout.addWidget(self._empty)

        self._selected_id: Optional[str] = None
        self.refresh()

    # ----- Loading ----------------------------------------------------------
    def refresh(self) -> None:
        q = self._search.text().strip()
        try:
            entries = self.ctx.history_store.search(q) if q else self.ctx.history_store.get_all()
        except Exception:
            entries = []

        self._table.setRowCount(0)
        if not entries:
            self._table.setVisible(False)
            self._empty.setVisible(True)
            self._selected_id = None
            self._detail_meta.setText("Select an entry to view details.")
            self._detail_text.clear()
            self._segments_text.clear()
            return

        self._table.setVisible(True)
        self._empty.setVisible(False)
        self._table.setRowCount(len(entries))
        for r, e in enumerate(entries):
            row_vals = [
                e.date_str, e.filename, e.model_name,
                e.language or "auto", e.task or "transcribe", str(e.chars),
            ]
            for c, val in enumerate(row_vals):
                item = QTableWidgetItem(str(val))
                if c == 1:
                    item.setToolTip(e.file_path or e.filename)
                if c in (0, 2, 3, 4, 5):
                    item.setTextAlignment(Qt.AlignCenter)
                self._table.setItem(r, c, item)
            # Stash the entry id on the date cell for retrieval.
            self._table.item(r, 0).setData(Qt.UserRole, e.id)

        self._table.resizeColumnsToContents()
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.log(f"Loaded {len(entries)} history entries")

    # ----- Selection --------------------------------------------------------
    def _on_search(self, _text: str) -> None:
        self.refresh()

    def _selected_entry(self) -> Optional[HistoryEntry]:
        items = self._table.selectedItems()
        if not items:
            return None
        row = items[0].row()
        id_item = self._table.item(row, 0)
        if not id_item:
            return None
        entry_id = id_item.data(Qt.UserRole)
        if not entry_id:
            return None
        try:
            return self.ctx.history_store.get(entry_id)
        except Exception:
            return None

    def _on_select(self) -> None:
        e = self._selected_entry()
        if not e:
            self._detail_meta.setText("Select an entry to view details.")
            self._detail_text.clear()
            self._segments_text.clear()
            if self._waveform_widget is not None:
                self._waveform_widget.setVisible(False)
            return
        self._selected_id = e.id
        self._detail_meta.setText(
            f"<b>File:</b> {e.filename} &nbsp;&nbsp; "
            f"<b>Model:</b> {e.model_name} &nbsp;&nbsp; "
            f"<b>Language:</b> {e.language or 'auto'} &nbsp;&nbsp; "
            f"<b>Task:</b> {e.task or 'transcribe'} &nbsp;&nbsp; "
            f"<b>Date:</b> {e.date_str} &nbsp;&nbsp; "
            f"<b>Duration:</b> {e.duration_seconds:.1f}s &nbsp;&nbsp; "
            f"<b>Processed:</b> {e.processing_seconds:.1f}s"
        )
        self._detail_text.setPlainText(e.text or "")

        # Waveform: reconstruct from serialized data if the entry has it
        # (Live sessions have waveform_data; offline transcriptions don't)
        if self._waveform_widget is not None:
            wd = getattr(e, "waveform_data", None)
            if wd:
                try:
                    from ..audio_imports import get_waveform_model
                    WaveformModel = get_waveform_model()
                    model = WaveformModel.from_serializable(wd)
                    self._waveform_widget.set_model(model)
                    self._waveform_widget.setVisible(True)
                    # Enable Play button if audio file exists
                    if self._hist_play_btn is not None:
                        can_play = self._waveform_widget.can_play()
                        self._hist_play_btn.setEnabled(can_play)
                except Exception:
                    self._waveform_widget.setVisible(False)
                    if self._hist_play_btn is not None:
                        self._hist_play_btn.setEnabled(False)
            else:
                self._waveform_widget.setVisible(False)
                if self._hist_play_btn is not None:
                    self._hist_play_btn.setEnabled(False)

        segs = e.segments or []
        if not segs:
            self._segments_text.setPlainText("(no segment data)")
            return
        lines = []
        for i, s in enumerate(segs, 1):
            if isinstance(s, dict):
                start = s.get("start", 0.0) or 0.0
                end = s.get("end", 0.0) or 0.0
                txt = s.get("text", "") or ""
                spk = s.get("speaker", "") or ""
            else:
                start = getattr(s, "start", 0.0) or 0.0
                end = getattr(s, "end", 0.0) or 0.0
                txt = getattr(s, "text", "") or ""
                spk = getattr(s, "speaker", "") or ""
            tag = f"[{spk}] " if spk else ""
            lines.append(f"{i:3d}  {start:7.2f} → {end:7.2f}  {tag}{txt.strip()}")
        self._segments_text.setPlainText("\n".join(lines))

    # ----- Actions ----------------------------------------------------------
    def _on_hist_play_clicked(self) -> None:
        """Play/pause the recorded audio from the History detail panel."""
        if self._waveform_widget is None:
            return
        if self._waveform_widget.is_playing:
            self._waveform_widget.pause()
            self._hist_play_btn.setText("▶ Play")
        else:
            self._waveform_widget.play()
            self._hist_play_btn.setText("⏸ Pause")
            self._hist_stop_btn.setEnabled(True)

    def _on_hist_stop_clicked(self) -> None:
        """Stop playback and reset cursor."""
        if self._waveform_widget is None:
            return
        self._waveform_widget.stop()
        self._hist_play_btn.setText("▶ Play")
        self._hist_stop_btn.setEnabled(False)

    def _on_clear_all(self) -> None:
        try:
            if not self.ctx.history_store.get_all():
                return
        except Exception:
            return
        btn = QMessageBox.question(
            self, "Clear all history?",
            "This permanently deletes ALL transcription history.\n"
            "This cannot be undone.\n\nProceed?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if btn == QMessageBox.Yes:
            try:
                self.ctx.history_store.clear()
                self.log("Cleared all history")
            except Exception as e:
                self.log(f"Clear failed: {e}")
            self.refresh()

    def _on_delete(self) -> None:
        e = self._selected_entry()
        if not e:
            return
        btn = QMessageBox.question(
            self, "Delete entry?",
            f"Delete history entry for '{e.filename}'?\nThis cannot be undone.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if btn == QMessageBox.Yes:
            try:
                self.ctx.history_store.delete(e.id)
                self.log(f"Deleted history entry: {e.filename}")
            except Exception as ex:
                self.log(f"Delete failed: {ex}")
            self.refresh()

    def _on_duplicate(self) -> None:
        e = self._selected_entry()
        if not e:
            return
        try:
            new = self.ctx.history_store.duplicate(e.id)
            if new:
                self.log(f"Duplicated history entry: {e.filename}")
        except Exception as ex:
            self.log(f"Duplicate failed: {ex}")
        self.refresh()

    def _on_reopen(self) -> None:
        e = self._selected_entry()
        if not e:
            return
        # Push entry into the shared context so the Transcription + Export pages
        # can pick it up immediately.
        self.ctx.set_last_transcript(e.text or "", e.segments or [], e.filename or "")
        self.log(f"Re-opened history entry: {e.filename}")
        self.ctx.navigate("transcription")

    def _on_export_again(self) -> None:
        e = self._selected_entry()
        if not e:
            return
        self.ctx.set_last_transcript(e.text or "", e.segments or [], e.filename or "")
        self.log(f"Re-opened '{e.filename}' for export")
        self.ctx.navigate("export")

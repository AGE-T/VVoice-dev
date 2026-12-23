"""History: every finished transcript, searchable."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .base_page import BasePage
from ..widgets.transcript_panel import TranscriptPanel
from ...audio import WaveformModel, WaveformWidget
from ...transcript import LANGUAGE_NAMES, clock

_COLUMNS = ["Date", "Name", "Length", "Language"]


class HistoryPage(BasePage):
    def __init__(self, ctx):
        super().__init__(ctx, "History", "Every finished transcript is kept here.")

        bar = QHBoxLayout()
        self._search = QLineEdit()
        self._search.setPlaceholderText("Search in names and texts…")
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self.refresh)
        bar.addWidget(self._search, 1)
        self._del_btn = QPushButton("Delete")
        self._del_btn.clicked.connect(self._on_delete)
        bar.addWidget(self._del_btn)
        self._clear_btn = QPushButton("Delete all…")
        self._clear_btn.clicked.connect(self._on_clear_all)
        bar.addWidget(self._clear_btn)
        self.content_layout.addLayout(bar)

        self._splitter = QSplitter(Qt.Vertical)
        self._table = QTableWidget(0, len(_COLUMNS))
        self._table.setHorizontalHeaderLabels(_COLUMNS)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self._table.setShowGrid(False)
        self._table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self._table.itemSelectionChanged.connect(self._on_select)
        self._splitter.addWidget(self._table)

        detail = QWidget()
        column = QVBoxLayout(detail)
        column.setContentsMargins(0, 8, 0, 0)
        self._sound = QWidget()                    # live recordings can be played
        sound = QHBoxLayout(self._sound)
        sound.setContentsMargins(0, 0, 0, 0)
        self._play_btn = QPushButton("Play")
        self._play_btn.clicked.connect(self._on_play)
        sound.addWidget(self._play_btn)
        self._waveform = WaveformWidget()
        self._waveform.setFixedHeight(60)
        self._waveform.playback_finished.connect(lambda: self._play_btn.setText("Play"))
        sound.addWidget(self._waveform, 1)
        self._sound.hide()
        column.addWidget(self._sound)
        self._panel = TranscriptPanel(ctx, "Choose a transcript from the list.")
        column.addWidget(self._panel, 1)
        self._splitter.addWidget(detail)
        self._splitter.setSizes([240, 460])
        self.content_layout.addWidget(self._splitter, 1)

        self._empty = QLabel()
        self._empty.setAlignment(Qt.AlignCenter)
        self._empty.setStyleSheet("color: #8b949e;")
        self.content_layout.addWidget(self._empty, 1)
        self.refresh()

    # ---- list ----------------------------------------------------------
    def refresh(self, *_) -> None:
        query = self._search.text().strip()
        store = self.ctx.history_store
        entries = store.search(query) if query else store.get_all()
        selected = self._panel.entry.id if self._panel.entry else None
        self._table.blockSignals(True)
        self._table.setRowCount(len(entries))
        self._table.clearSelection()
        for r, e in enumerate(entries):
            language = "" if e.language in ("", "auto", None) else LANGUAGE_NAMES.get(e.language, e.language)
            name = "Live recording" if e.filename == "live_session" else e.filename
            for c, value in enumerate((e.date_str, name, clock(e.duration_seconds), language)):
                item = QTableWidgetItem(value)
                item.setData(Qt.UserRole, e.id)
                self._table.setItem(r, c, item)
            if e.id == selected:
                self._table.selectRow(r)
        self._table.blockSignals(False)
        self._splitter.setVisible(bool(entries))
        self._empty.setVisible(not entries)
        self._empty.setText("Nothing matches the search." if query else
                            "Nothing here yet. Finished transcripts appear by themselves.")
        self._clear_btn.setEnabled(bool(store.get_all()))
        self._on_select()

    def _selected(self):
        rows = self._table.selectionModel().selectedRows()
        return self.ctx.history_store.get(rows[0].data(Qt.UserRole)) if rows else None

    def _on_select(self) -> None:
        entry = self._selected()
        self._del_btn.setEnabled(entry is not None)
        if entry is self._panel.entry:
            return
        self._waveform.stop()
        self._play_btn.setText("Play")
        self._panel.show_entry(entry)
        self._sound.hide()
        if entry is not None and entry.waveform_data:
            self._waveform.set_model(WaveformModel.from_serializable(entry.waveform_data))
            self._sound.setVisible(self._waveform.can_play())

    # ---- actions -------------------------------------------------------
    def _on_play(self) -> None:
        if self._waveform.is_playing:
            self._waveform.pause()
        else:
            self._waveform.play()
        self._play_btn.setText("Pause" if self._waveform.is_playing else "Play")

    def _ask(self, question: str) -> bool:
        return QMessageBox.question(self, "Delete", question, QMessageBox.Yes | QMessageBox.No,
                                    QMessageBox.No) == QMessageBox.Yes

    def _on_delete(self) -> None:
        entry = self._selected()
        if entry and self._ask(f"Delete the transcript of “{entry.filename}”?\n"
                               "The recording itself stays. This cannot be undone."):
            self.ctx.history_store.delete(entry.id)
            self.refresh()

    def _on_clear_all(self) -> None:
        count = len(self.ctx.history_store.get_all())
        if self._ask(f"Delete all {count} transcripts?\n"
                     "The recordings themselves stay. This cannot be undone."):
            self.ctx.history_store.clear()
            self.refresh()

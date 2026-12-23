"""A finished transcript: text, speaker names, saving and copying."""
from __future__ import annotations

import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QScrollArea, QTextEdit, QVBoxLayout, QWidget,
)

from ... import transcript as tr
from .bar_button import BarButton


class SaveDialog(QDialog):
    """Which file to make of the transcript."""

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self._settings = settings
        self.setWindowTitle("Save transcript")
        form = QFormLayout(self)
        form.setSpacing(12)
        self.format = QComboBox()
        for key, name, _ in tr.FORMATS:
            self.format.addItem(name, key)
        self.format.setCurrentIndex(max(0, self.format.findData(settings.get("export_format"))))
        self.speakers = QCheckBox("Show who is speaking")
        self.speakers.setChecked(settings.get("export_speakers"))
        self.times = QCheckBox("Show times")
        self.times.setChecked(settings.get("export_times"))
        form.addRow("Save as", self.format)
        form.addRow("", self.speakers)
        form.addRow("", self.times)
        buttons = QDialogButtonBox()
        buttons.addButton("Save…", QDialogButtonBox.AcceptRole)
        buttons.addButton(QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.format.currentIndexChanged.connect(self._sync)
        self._sync()

    def _sync(self, *_) -> None:
        # Subtitles and tables always have times, JSON always has everything.
        self.times.setVisible(tr.FORMATS[self.format.currentIndex()][2])
        self.speakers.setVisible(self.format.currentData() != "json")
        self.adjustSize()

    def accept(self) -> None:
        self._settings.set("export_format", self.format.currentData())
        self._settings.set("export_speakers", self.speakers.isChecked())
        self._settings.set("export_times", self.times.isChecked())
        super().accept()


class TranscriptPanel(QWidget):
    """Shows one history entry. Names given to the speakers are stored in it."""

    renamed = Signal()

    def __init__(self, ctx, placeholder: str = "", bar: QHBoxLayout | None = None):
        """`bar` is a row of the page that gets the buttons; without it the panel has its own."""
        super().__init__()
        self.ctx = ctx
        self.entry = None
        self._names: dict[str, QLineEdit] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        own_bar = bar is None
        if own_bar:
            bar = QHBoxLayout()
        bar.setSpacing(10)
        self.summary = QLabel()
        self.summary.setObjectName("caption")
        self.summary.setWordWrap(True)
        bar.addWidget(self.summary, 1)
        self.copy_button = BarButton("Copy text", "copy")
        self.copy_button.clicked.connect(self.copy)
        self.save_button = BarButton("Save as…", "save")
        self.save_button.clicked.connect(self.save)
        bar.addWidget(self.copy_button)
        bar.addWidget(self.save_button)
        if own_bar:
            layout.addLayout(bar)

        row = QHBoxLayout()
        row.setSpacing(12)
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        self.text.setPlaceholderText(placeholder)
        self.text.setMinimumHeight(160)
        row.addWidget(self.text, 1)
        self._side = QScrollArea()
        self._side.setWidgetResizable(True)
        self._side.setFrameShape(QScrollArea.NoFrame)
        self._side.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._side.setFixedWidth(230)
        row.addWidget(self._side)
        layout.addLayout(row, 1)
        self.show_entry(None)

    # ---- content -------------------------------------------------------
    def show_entry(self, entry) -> None:
        self.entry = entry
        has_text = bool(entry and (entry.text or entry.segments))
        self.copy_button.setEnabled(has_text)
        self.save_button.setEnabled(has_text)
        self._build_names()
        self._render()

    def segments(self) -> list:
        """The segments with the speakers' names."""
        if self.entry is None:
            return []
        plain = [{"start": 0.0, "end": self.entry.duration_seconds,
                  "text": self.entry.text, "speaker": None}]
        return tr.with_names(self.entry.segments or plain, self.entry.speaker_names)

    def _render(self) -> None:
        e = self.entry
        if e is None:
            self.text.clear()
            self.summary.clear()
            return
        position = self.text.verticalScrollBar().value()
        segments = self.segments()
        if e.segments:
            self.text.setHtml(tr.to_html(segments))
        else:
            self.text.setPlainText(e.text)
        self.text.verticalScrollBar().setValue(position)
        words = sum(len((s.get("text") or "").split()) for s in segments)
        parts = [f"{words:,} words".replace(",", " ")]
        if e.duration_seconds:
            parts.append(f"{tr.clock(e.duration_seconds)} long")
        if e.language and e.language != "auto":
            parts.append(tr.LANGUAGE_NAMES.get(e.language, e.language))
        if e.task == "translate":
            parts.append("translated to English")
        self.summary.setText("  ·  ".join(parts))

    def _build_names(self) -> None:
        self._names.clear()
        found = tr.speakers(self.entry.segments) if self.entry else {}
        self._side.setVisible(bool(found))
        host = QWidget()
        column = QVBoxLayout(host)
        column.setContentsMargins(0, 0, 8, 0)
        column.setSpacing(6)
        title = QLabel("SPEAKERS")
        title.setObjectName("sectionLabel")
        column.addWidget(title)
        hint = QLabel("Type a name to replace the label everywhere. "
                      "Give two of them the same name to join them.")
        hint.setObjectName("caption")
        hint.setWordWrap(True)
        column.addWidget(hint)
        for label, seconds in found.items():
            edit = QLineEdit((self.entry.speaker_names or {}).get(label, ""))
            edit.setPlaceholderText(label)
            edit.editingFinished.connect(self.apply_names)
            time = QLabel(f"{label}, speaks {tr.clock(seconds)}")
            time.setObjectName("caption")
            column.addWidget(time)
            column.addWidget(edit)
            self._names[label] = edit
        column.addStretch()
        self._side.setWidget(host)

    def apply_names(self) -> None:
        if self.entry is None:
            return
        names = {k: e.text().strip() for k, e in self._names.items() if e.text().strip()}
        if names != (self.entry.speaker_names or {}):
            self.entry.speaker_names = names
            self.ctx.history_store.save()
            self._render()
            self.renamed.emit()

    # ---- actions -------------------------------------------------------
    def copy(self) -> None:
        self.apply_names()
        QGuiApplication.clipboard().setText(tr.to_text(self.segments()))
        self.ctx.log("The text is on the clipboard.")

    def save(self) -> None:
        self.apply_names()
        dialog = SaveDialog(self.ctx.settings, self)
        if not dialog.exec():
            return
        fmt = dialog.format.currentData()
        title = os.path.splitext(self.entry.filename)[0] or "Transcript"
        start = os.path.join(os.path.dirname(self.entry.file_path or ""), f"{title}.{fmt}")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save transcript", start, f"{dialog.format.currentText()} (*.{fmt})")
        if not path:
            return
        try:
            content = tr.render(fmt, title, self.segments(),
                                dialog.speakers.isChecked(), dialog.times.isChecked())
            with open(path, "wb") as f:
                f.write(content)
            self.ctx.log(f"Saved: {path}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Not saved", f"The file could not be written.\n\n{e}")

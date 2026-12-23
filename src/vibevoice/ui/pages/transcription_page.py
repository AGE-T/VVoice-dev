"""Files: add recordings, press Start, read and save the text."""
from __future__ import annotations

import os
import time
import uuid

from PySide6.QtCore import Qt, QTimer, Slot
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMessageBox, QProgressBar, QPushButton, QVBoxLayout,
)

from .base_page import BasePage
from .pipeline_worker import PipelineWorker
from ..widgets.transcript_panel import TranscriptPanel
from ...downloaders import huggingface_downloader as hub, speech_model
from ...store.history import HistoryEntry
from ...transcript import LANGUAGE_NAMES, clock
from ...utils.ffmpeg import ALL_SUPPORTED_FORMATS, is_supported_file

LANGUAGE_CODES = list(LANGUAGE_NAMES)

# Pipeline stage -> (where it starts in the file's progress bar, its share, text).
# The shares were measured on a 100-minute recording.
STAGES = {
    "Loading Audio": (0, 0, "Reading the recording"),
    "Voice Activity Detection": (0, 24, "Looking for speech"),
    "Speech Recognition": (24, 36, "Writing down the speech"),
    "Speaker Diarization": (60, 39, "Working out who is speaking"),
    "Building Transcript": (99, 0, "Finishing"),
    "Cancelled": (0, 0, "Cancelling"),
}


def fill_languages(combo: QComboBox, selected: str) -> None:
    for code, name in LANGUAGE_NAMES.items():
        combo.addItem(name, code)
    combo.setCurrentIndex(max(0, combo.findData(selected)))


class TranscriptionPage(BasePage):
    ICON_QUEUED = "•"
    ICON_WORKING = "▶"
    ICON_DONE = "✓"
    ICON_ERROR = "✗"

    def __init__(self, ctx):
        super().__init__(ctx, "Files", "Turn recordings and videos into text.")
        self._items: dict[str, tuple[str, str]] = {}   # row id -> (name, path)
        self._finished_ids: set[str] = set()
        self._run_ids: list[str] = []
        self._results: list[HistoryEntry] = []
        self._pipeline_worker: PipelineWorker | None = None
        self._current_file = ""
        self._speaker_warning_shown = False
        self._total_files = self._done_files = 0
        self._started = 0.0
        self._downloading = False
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self.setAcceptDrops(True)
        self._build_files()
        self._build_options()
        self._build_progress()
        self._build_results()
        self._update_action_state()

    # ---- layout --------------------------------------------------------
    def _build_files(self) -> None:
        self._drop_zone = _DropZone()
        self._drop_zone.choose.clicked.connect(self._browse_files)
        self.content_layout.addWidget(self._drop_zone)

        self._queue = QFrame()
        row = QHBoxLayout(self._queue)
        row.setContentsMargins(0, 0, 0, 0)
        self._file_list = QListWidget()
        self._file_list.setSelectionMode(QListWidget.ExtendedSelection)
        self._file_list.setFixedHeight(104)
        self._file_list.itemSelectionChanged.connect(self._update_action_state)
        row.addWidget(self._file_list, 1)
        side = QVBoxLayout()
        self._remove_btn = QPushButton("Remove")
        self._remove_btn.clicked.connect(self._remove_selected)
        self._clear_btn = QPushButton("Remove all")
        self._clear_btn.clicked.connect(self._clear_queue)
        side.addWidget(self._remove_btn)
        side.addWidget(self._clear_btn)
        side.addStretch()
        row.addLayout(side)
        self.content_layout.addWidget(self._queue)

    def _build_options(self) -> None:
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(QLabel("Language"))
        self._lang_combo = QComboBox()
        fill_languages(self._lang_combo, self.ctx.settings.get("default_language"))
        self._lang_combo.setToolTip("Choose it if the language is recognised wrongly.")
        self._lang_combo.currentIndexChanged.connect(
            lambda _: self.ctx.settings.set("default_language", self._lang_combo.currentData()))
        row.addWidget(self._lang_combo)

        row.addSpacing(12)
        row.addWidget(QLabel("Speakers"))
        self._speakers_combo = QComboBox()
        self._speakers_combo.addItem("Automatic", None)
        for n in range(1, 11):
            self._speakers_combo.addItem(str(n), n)
        self._speakers_combo.setToolTip(
            "If you know how many people speak, choose it: they are told apart more reliably.")
        row.addWidget(self._speakers_combo)

        row.addSpacing(12)
        self._translate_check = QCheckBox("Translate to English")
        self._translate_check.setChecked(self.ctx.settings.get("default_task") == "translate")
        row.addWidget(self._translate_check)
        row.addStretch()

        self._start_btn = QPushButton("Start")
        self._start_btn.setObjectName("start_btn")
        self._start_btn.setCursor(Qt.PointingHandCursor)
        self._start_btn.clicked.connect(self._on_start_clicked)
        row.addWidget(self._start_btn)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setMinimumHeight(36)
        self._cancel_btn.clicked.connect(self._on_cancel_clicked)
        row.addWidget(self._cancel_btn)
        self.content_layout.addLayout(row)

        self._hint = QLabel()
        self._hint.setObjectName("caption")
        self._hint.setWordWrap(True)
        self._hint.linkActivated.connect(self.ctx.navigate)
        self.content_layout.addWidget(self._hint)

    def _build_progress(self) -> None:
        self._progress = QFrame()
        column = QVBoxLayout(self._progress)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        row = QHBoxLayout()
        self._action_label = QLabel()
        row.addWidget(self._action_label, 1)
        self._elapsed_label = QLabel()
        self._elapsed_label.setObjectName("caption")
        row.addWidget(self._elapsed_label)
        column.addLayout(row)
        self._action_progress = QProgressBar()
        self._action_progress.setTextVisible(False)
        column.addWidget(self._action_progress)
        self._progress.hide()
        self.content_layout.addWidget(self._progress)

    def _build_results(self) -> None:
        self._result_selector = QComboBox()
        self._result_selector.currentIndexChanged.connect(self._on_result_selected)
        self._result_selector.hide()
        self.content_layout.addWidget(self._result_selector)
        self._panel = TranscriptPanel(self.ctx, "The text appears here.")
        self.content_layout.addWidget(self._panel, 1)

    # ---- queue ---------------------------------------------------------
    @Slot()
    def _browse_files(self) -> None:
        patterns = " ".join(f"*{e}" for e in sorted(ALL_SUPPORTED_FORMATS))
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Choose recordings", "", f"Audio and video ({patterns});;All files (*)")
        self._add_files(paths)

    @Slot(list)
    def _add_files(self, paths: list[str]) -> None:
        files, skipped = [], 0
        for p in paths:
            if os.path.isdir(p):
                files += [os.path.join(p, n) for n in sorted(os.listdir(p))
                          if is_supported_file(n) and os.path.isfile(os.path.join(p, n))]
            elif is_supported_file(p) and os.path.exists(p):
                files.append(p)
            else:
                skipped += 1
        for p in files:
            item_id = str(uuid.uuid4())
            self._items[item_id] = (os.path.basename(p), p)
            row = QListWidgetItem()
            row.setData(Qt.UserRole, item_id)
            row.setToolTip(p)
            self._file_list.addItem(row)
            self._set_row_status(item_id, self.ICON_QUEUED)
        if skipped:
            self.log(f"{skipped} file(s) skipped: not a sound or video file that can be read.")
        elif paths and not files:
            self.log("There is no sound or video file in that folder.")
        self._update_action_state()

    @Slot()
    def _remove_selected(self) -> None:
        for item in self._file_list.selectedItems():
            self._items.pop(item.data(Qt.UserRole), None)
            self._file_list.takeItem(self._file_list.row(item))
        self._update_action_state()

    @Slot()
    def _clear_queue(self) -> None:
        self._file_list.clear()
        self._items.clear()
        self._update_action_state()

    def _set_row_status(self, item_id: str, icon: str, suffix: str = "") -> None:
        for i in range(self._file_list.count()):
            item = self._file_list.item(i)
            if item.data(Qt.UserRole) == item_id:
                name = self._items.get(item_id, ("",))[0]
                item.setText(f"{icon}  {name}" + (f"  ({suffix})" if suffix else ""))

    def _set_status_by_name(self, filename: str, icon: str, suffix: str = "") -> None:
        """Files are processed in order, so of two files with the same name
        the first one that is not finished in this run is meant."""
        for item_id in self._run_ids:
            if self._items.get(item_id, ("",))[0] == filename:
                self._set_row_status(item_id, icon, suffix)
                if icon == self.ICON_DONE:
                    self._finished_ids.add(item_id)
                if icon in (self.ICON_DONE, self.ICON_ERROR):
                    self._run_ids.remove(item_id)
                return

    # ---- running -------------------------------------------------------
    def _busy(self) -> bool:
        return self._pipeline_worker is not None and self._pipeline_worker.isRunning()

    def _update_action_state(self) -> None:
        busy, count = self._busy(), self._file_list.count()
        self._queue.setVisible(count > 0)
        self._remove_btn.setEnabled(not busy and bool(self._file_list.selectedItems()))
        self._clear_btn.setEnabled(not busy)
        self._start_btn.setVisible(not busy)
        self._start_btn.setEnabled(count > 0)
        self._cancel_btn.setVisible(busy)
        self._cancel_btn.setEnabled(busy)
        hints = []
        if not speech_model.is_installed():
            hints.append(f"The first start also downloads the speech model ({speech_model.SIZE_TEXT}).")
        if not hub.has_hf_token():
            hints.append("Speakers cannot be told apart yet. "
                         '<a style="color:#10b981" href="settings">Set it up in Settings</a>')
        self._hint.setText("<br>".join(hints))
        self._hint.setVisible(bool(hints) and not busy)

    @Slot()
    def _on_start_clicked(self) -> None:
        if self._busy():
            return
        # Finished files are skipped, unless everything is finished: then
        # Start means "do them again" (e.g. with other options).
        ids = [self._file_list.item(i).data(Qt.UserRole) for i in range(self._file_list.count())]
        self._run_ids = [i for i in ids if i not in self._finished_ids] or ids
        if not self._run_ids:
            return
        task = "translate" if self._translate_check.isChecked() else "transcribe"
        self.ctx.settings.set("default_task", task)
        speakers = self._speakers_combo.currentData()
        files = [self._items[i][1] for i in self._run_ids]
        self._pipeline_worker = w = PipelineWorker(
            files, language=self._lang_combo.currentData(),
            min_speakers=speakers, max_speakers=speakers, advanced_options={"task": task})
        w.progress.connect(self._on_progress)
        w.status.connect(self._on_status)
        w.engine_status.connect(self._on_engine_status)
        w.file_done.connect(self._on_pipeline_file_done)
        w.file_error.connect(self._on_pipeline_file_error)
        w.finished_all.connect(self._on_pipeline_all_done)
        # finished_all comes from the thread itself, just before it ends.
        w.finished.connect(self._update_action_state)

        self._total_files, self._done_files = len(files), 0
        self._current_file = ""
        for item_id in self._run_ids:
            self._set_row_status(item_id, self.ICON_QUEUED)
        self._downloading = not speech_model.is_installed()
        self._action_label.setText("Preparing…")
        self._action_progress.setRange(0, 0)       # moves without a value
        self._progress.show()
        self._started = time.time()
        self._tick()
        self._timer.start(1000)
        w.start()
        self._update_action_state()

    @Slot()
    def _on_cancel_clicked(self) -> None:
        if self._pipeline_worker is not None:
            self._pipeline_worker.cancel()
        self._cancel_btn.setEnabled(False)
        self._action_label.setText("Cancelling…")

    def _tick(self) -> None:
        self._elapsed_label.setText(clock(time.time() - self._started))
        if self._downloading and not self._current_file:
            if speech_model.is_installed():
                self._downloading = False
                self._action_label.setText("Preparing…")
            else:
                self._action_label.setText(
                    f"Downloading the speech model, {speech_model.percent()}% "
                    f"of {speech_model.SIZE_TEXT} (only the first time)")

    @Slot(str, float)
    def _on_progress(self, stage: str, percent: float) -> None:
        if stage not in STAGES:
            return
        start, share, text = STAGES[stage]
        self._action_progress.setRange(0, 100)
        self._action_progress.setValue(round(start + share * percent / 100))
        if self._cancel_btn.isEnabled():
            which = f"{self._current_file}: " if self._total_files > 1 else ""
            self._action_label.setText(f"{which}{text}…")

    @Slot(str)
    def _on_status(self, message: str) -> None:
        if message.startswith("Starting: "):
            self._current_file = message[len("Starting: "):]
            self._set_status_by_name(self._current_file, self.ICON_WORKING)

    @Slot(dict)
    def _on_engine_status(self, status: dict) -> None:
        """Say it once when the speakers cannot be told apart."""
        if status.get("speaker") != "pass-through" or self._speaker_warning_shown:
            return
        self._speaker_warning_shown = True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Speakers are not told apart")
        box.setText("The text will be complete, but everything is marked as one speaker.")
        box.setInformativeText(
            "Speaker recognition could not start. Open Settings, and press Check "
            "under Speaker recognition to see what is missing.")
        if status.get("speaker_error"):
            box.setDetailedText(status["speaker_error"] + "\n\n"
                                + (status.get("speaker_traceback") or ""))
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.open()                                 # the work goes on behind it

    @Slot(str, str, list, dict)
    def _on_pipeline_file_done(self, filename: str, text: str, segments: list, stats: dict) -> None:
        self._done_files += 1
        self._set_status_by_name(filename, self.ICON_DONE)
        entry = HistoryEntry(
            id=str(uuid.uuid4()), timestamp=time.time(), filename=filename,
            file_path=stats.get("file_path", ""), model_id=stats.get("engine", "pipeline"),
            model_name=stats.get("model_name", "Pipeline"),
            language=stats.get("language", "auto"), task=stats.get("task", "transcribe"),
            text=text, segments=segments,
            duration_seconds=float(stats.get("duration_seconds", 0.0)),
            processing_seconds=float(stats.get("processing_seconds", 0.0)),
            chars=len(text), engine=stats.get("engine", "pipeline"))
        self.ctx.history_store.add(entry)
        self._results.append(entry)
        self._result_selector.addItem(filename)
        self._result_selector.setVisible(len(self._results) > 1)
        self._result_selector.setCurrentIndex(len(self._results) - 1)
        self._panel.show_entry(entry)

    @Slot(str, str)
    def _on_pipeline_file_error(self, filename: str, error: str) -> None:
        if error == "cancelled":
            self._set_status_by_name(filename, self.ICON_ERROR, "cancelled")
            return
        self._set_status_by_name(filename, self.ICON_ERROR, "failed")
        where = f"“{filename}” could not be processed." if filename != "pipeline" else \
            "The speech recognition could not start."
        box = QMessageBox(QMessageBox.Warning, "Something went wrong", where, QMessageBox.Ok, self)
        box.setInformativeText(error)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.open()

    @Slot()
    def _on_pipeline_all_done(self) -> None:
        self._timer.stop()
        self._progress.hide()
        took = clock(time.time() - self._started)
        done, total = self._done_files, self._total_files
        self.log(f"Done in {took}." if done == total else f"{done} of {total} files are done.")
        self._update_action_state()

    @Slot(int)
    def _on_result_selected(self, index: int) -> None:
        if 0 <= index < len(self._results):
            self._panel.show_entry(self._results[index])

    def refresh(self) -> None:
        self._update_action_state()

    # Files can be dropped anywhere on the page.
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        self._add_files([u.toLocalFile() for u in event.mimeData().urls() if u.toLocalFile()])
        event.acceptProposedAction()


class _DropZone(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("dropZone")
        self.setStyleSheet(
            "QFrame#dropZone { border: 2px dashed #30363d; border-radius: 10px; }"
            "QFrame#dropZone:hover { border-color: #10b981; }")
        row = QHBoxLayout(self)
        row.setContentsMargins(20, 14, 20, 14)
        text = QLabel("Drop recordings, videos or folders here, or")
        self.choose = QPushButton("Choose files…")
        self.choose.setCursor(Qt.PointingHandCursor)
        row.addStretch()
        row.addWidget(text)
        row.addWidget(self.choose)
        row.addStretch()

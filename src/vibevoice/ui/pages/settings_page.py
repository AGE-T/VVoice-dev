"""Settings: only what changes how the application works."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QStandardPaths, Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFrame, QGroupBox, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QScrollArea, QTextEdit, QVBoxLayout, QWidget,
)

from .base_page import BasePage
from ...native.runtime import missing_files
from ...pipeline.engine_pool import engine_pool

LICENSES = [
    ("NVIDIA Canary 1B v2 (speech recognition), converted to ONNX", "CC BY 4.0"),
    ("pyannote segmentation 3.0 and speaker-diarization 3.1 (speaker recognition), converted to ONNX",
     "MIT License, © CNRS"),
    ("WeSpeaker ResNet34-LM, VoxCeleb (voice prints), converted to ONNX", "CC BY 4.0"),
    ("Silero VAD (finding speech)", "MIT License, © Silero Team"),
    ("ONNX Runtime, DirectML", "MIT License, © Microsoft"),
    ("PySide6 / Qt 6, with FFmpeg", "LGPL v3; FFmpeg: LGPL v2.1 or later"),
    ("Python, NumPy, SciPy", "PSF License; BSD licenses"),
    ("soundfile / libsndfile, soxr", "BSD License; LGPL v2.1 or later"),
    ("sounddevice / PortAudio, tokenizers, python-docx", "MIT License; Apache License 2.0; MIT License"),
]


class SettingsPage(BasePage):
    def __init__(self, ctx):
        super().__init__(ctx, "Settings", "")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        host = QWidget()
        host.setMaximumWidth(820)
        self._column = QVBoxLayout(host)
        self._column.setContentsMargins(0, 0, 8, 0)
        self._column.setSpacing(12)
        self._build_model()
        self._build_live()
        self._build_help()
        self._column.addStretch()
        scroll.setWidget(host)
        self.content_layout.addWidget(scroll)
        self.refresh()

    # ---- layout --------------------------------------------------------
    def _group(self, title: str) -> QVBoxLayout:
        box = QGroupBox(title)
        column = QVBoxLayout(box)
        column.setSpacing(8)
        self._column.addWidget(box)
        return column

    @staticmethod
    def _row(column: QVBoxLayout, *widgets) -> None:
        """The first widget takes the free space."""
        row = QHBoxLayout()
        for n, w in enumerate(widgets):
            row.addWidget(w, 0 if n else 1)
        column.addLayout(row)

    @staticmethod
    def _button(text: str, action) -> QPushButton:
        b = QPushButton(text)
        b.setCursor(Qt.PointingHandCursor)
        b.clicked.connect(lambda: action())
        return b

    @staticmethod
    def _label(text: str = "", caption: bool = False) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        if caption:
            label.setObjectName("caption")
        return label

    def _build_model(self) -> None:
        g = self._group("SPEECH MODEL")
        self._model_status = self._label()
        self._free_btn = self._button("Free graphics memory", self._free_memory)
        self._free_btn.setToolTip("Unloads the models, for example before a game. "
                                  "They load again at the next start.")
        self._row(g, self._model_status, self._free_btn)

    def _build_live(self) -> None:
        g = self._group("LIVE RECORDINGS")
        self._keep_audio = QCheckBox("Keep the sound, not only the text")
        self._keep_audio.toggled.connect(self._set_keep_audio)
        g.addWidget(self._keep_audio)
        self._audio_folder = self._label(caption=True)
        self._audio_folder_btn = self._button("Change folder…", self._choose_audio_dir)
        self._row(g, self._audio_folder, self._audio_folder_btn)

    def _build_help(self) -> None:
        g = self._group("HELP")
        self._row(g, self._label("Something does not work?"),
                  self._button("Check the computer", lambda: self.ctx.navigate("diagnostics")))
        self._row(g, self._label("Components made by others"),
                  self._button("Licenses", self._show_licenses))
        self._row(g, self._label("Start over with the original settings"),
                  self._button("Restore defaults…", self._reset))

    # ---- values --------------------------------------------------------
    def refresh(self) -> None:
        s = self.ctx.settings
        self._show_model()
        self._keep_audio.setChecked(bool(s.get("live_save_audio")))
        music = QStandardPaths.writableLocation(QStandardPaths.MusicLocation)
        self._audio_folder.setText(
            s.get("live_audio_save_location") or str(Path(music) / "VibeVoice Studio"))
        self._set_keep_audio(self._keep_audio.isChecked())

    def _set_keep_audio(self, on: bool) -> None:
        self.ctx.settings.set("live_save_audio", on)
        self._audio_folder.setEnabled(on)
        self._audio_folder_btn.setEnabled(on)

    def _choose_audio_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Folder for live recordings",
                                                self._audio_folder.text())
        if path:
            self.ctx.settings.set("live_audio_save_location", path)
            self._audio_folder.setText(path)

    # ---- speech model --------------------------------------------------
    def _show_model(self) -> None:
        self._model_status.setText(
            "Some files of the application are missing. Install it again." if missing_files() else
            "Ready to use. It knows 25 languages and tells speakers apart.\n"
            "Your recordings never leave this computer.")
        self._free_btn.setVisible(engine_pool.is_cached("", "asr"))

    def _working(self) -> bool:
        files, live = self.ctx.get_page("transcription"), self.ctx.get_page("live")
        return files._busy() or live._is_recording

    def _free_memory(self) -> None:
        if self._working():
            self.log("The model is working now. Try it when the text is finished.")
            return
        engine_pool.unload_all()
        self._show_model()

    # ---- help ----------------------------------------------------------
    def _show_licenses(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Licenses")
        dialog.resize(560, 360)
        column = QVBoxLayout(dialog)
        text = QTextEdit()
        text.setReadOnly(True)
        text.setHtml("".join(f"<p><b>{name}</b><br>{terms}</p>" for name, terms in LICENSES))
        column.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        column.addWidget(buttons)
        dialog.exec()

    def _reset(self) -> None:
        if QMessageBox.question(
                self, "Restore defaults",
                "Restore the original settings?\n\nThe transcripts stay.") != QMessageBox.Yes:
            return
        self.ctx.settings.reset_to_defaults()
        self.refresh()
        self.log("The original settings are used from the next start of the application.")

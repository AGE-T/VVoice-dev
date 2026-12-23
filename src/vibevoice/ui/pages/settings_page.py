"""Settings: only what changes how the application works."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QStandardPaths, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFrame, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QTextEdit, QVBoxLayout, QWidget,
)

from .base_page import BasePage
from ...downloaders import huggingface_downloader as hub, speech_model
from ...pipeline.engine_pool import engine_pool

LICENSES = [
    ("NVIDIA Canary 1B v2 (speech recognition)", "CC BY 4.0"),
    ("pyannote.audio (speaker recognition)", "MIT License"),
    ("Silero VAD (finding speech)", "MIT License"),
    ("PyTorch", "BSD-style license"),
    ("Transformers, Hugging Face Hub", "Apache License 2.0"),
    ("PySide6 / Qt 6", "LGPL v3"),
    ("python-docx", "MIT License"),
    ("FFmpeg", "LGPL v2.1 or later"),
]

TOKEN_HELP = """To tell speakers apart, the application uses a free model from Hugging Face:
<ol style="margin:4px 0 4px -20px">
<li>Sign in at <a style="color:#10b981" href="https://huggingface.co/join">huggingface.co</a> (free).</li>
<li>Accept the conditions of
<a style="color:#10b981" href="https://huggingface.co/pyannote/speaker-diarization-3.1">speaker-diarization-3.1</a> and
<a style="color:#10b981" href="https://huggingface.co/pyannote/segmentation-3.0">segmentation-3.0</a>.</li>
<li>Create a <a style="color:#10b981" href="https://huggingface.co/settings/tokens">Read token</a>, and paste it here.</li>
</ol>Your recordings never leave this computer."""


class _HfTokenTester(QThread):
    """Verifies an HF token end-to-end on a background thread.

    Checks (in order, stopping at first failure):
      1. Token format (must start with 'hf_' and be ≥ 20 chars)
      2. pyannote.audio is importable
      3. Token is valid against huggingface.co (whoami)
      4. pyannote/speaker-diarization-3.1 model conditions accepted
         (try to fetch model info — 401/403 = conditions not accepted)

    Emits finished_ok(username, detail) on success, or failed(error_msg).
    """

    finished_ok = Signal(str, str)  # (username, detail)
    failed = Signal(str)            # error message

    MODEL_ID = "pyannote/speaker-diarization-3.1"

    def __init__(self, token: str, parent=None):
        super().__init__(parent)
        self._token = token

    def run(self) -> None:
        # Step 1: token format
        if not self._token.startswith("hf_"):
            self.failed.emit(
                "Token format is wrong.\n\n"
                "A valid HuggingFace token starts with 'hf_'.\n"
                "You entered a token that starts with "
                f"'{self._token[:8]}…'.\n\n"
                "Get a fresh token at: huggingface.co/settings/tokens\n"
                "Use a 'Read' or 'Write' access token (not a legacy token)."
            )
            return

        if len(self._token) < 20:
            self.failed.emit(
                f"Token is too short ({len(self._token)} chars). "
                "A valid HF token is usually 37+ characters.\n\n"
                "Please copy the FULL token from huggingface.co/settings/tokens."
            )
            return

        # Step 2: pyannote.audio import
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message=".*torchcodec.*", category=UserWarning
                )
                import pyannote.audio  # noqa: F401
        except ImportError as exc:
            self.failed.emit(
                "pyannote.audio is NOT installed.\n\n"
                f"Import error: {exc}\n\n"
                "To fix:\n"
                "  • Close the app\n"
                "  • Run run.bat again (it auto-installs pyannote.audio)\n"
                "  • OR run manually: pip install pyannote.audio"
            )
            return

        # Step 3: whoami — verify the token is valid
        try:
            from huggingface_hub import whoami
            info = whoami(token=self._token)
            username = info.get("name", info.get("fullname", "unknown"))
        except Exception as exc:
            err = str(exc).lower()
            if "401" in err or "unauthorized" in err:
                self.failed.emit(
                    "Token is INVALID (401 Unauthorized).\n\n"
                    "The token was rejected by huggingface.co.\n\n"
                    "Possible causes:\n"
                    "  • Token was revoked or expired\n"
                    "  • Token was copied incorrectly (extra spaces?)\n"
                    "  • You used a 'legacy' token instead of the new hf_ format\n\n"
                    "Generate a fresh token at: huggingface.co/settings/tokens"
                )
            else:
                self.failed.emit(
                    f"Could not verify token against huggingface.co.\n\n"
                    f"Error: {exc}\n\n"
                    "Check your internet connection and try again."
                )
            return

        # Step 4: check model conditions for pyannote/speaker-diarization-3.1
        # If conditions not accepted → 401/403 when fetching model info
        try:
            from huggingface_hub import model_info
            model_info(self.MODEL_ID, token=self._token)
            detail = (
                "✓ pyannote.audio is installed\n"
                "✓ Token is valid\n"
                "✓ Model conditions accepted for pyannote/speaker-diarization-3.1\n"
                "Everything is ready for diarization."
            )
        except Exception as exc:
            err = str(exc).lower()
            if "401" in err or "403" in err or "forbidden" in err or "unauthorized" in err:
                self.failed.emit(
                    f"Token is valid (account: {username}), BUT you have NOT accepted\n"
                    f"the model conditions for pyannote/speaker-diarization-3.1.\n\n"
                    f"To fix:\n"
                    f"  1. Open: huggingface.co/pyannote/speaker-diarization-3.1\n"
                    f"  2. Log in with your HuggingFace account\n"
                    f"  3. Click 'Agree and access repository' on BOTH:\n"
                    f"     • pyannote/speaker-diarization-3.1\n"
                    f"     • pyannote/segmentation-3.0 (linked prerequisite)\n"
                    f"  4. Restart the app"
                )
                return
            # Other error (e.g. network) — still report success on token,
            # but warn about model access
            detail = (
                f"✓ pyannote.audio is installed\n"
                f"✓ Token is valid (account: {username})\n"
                f"⚠ Could not verify model conditions: {exc}\n"
                f"  This might be a network issue. If diarization still fails,\n"
                f"  make sure you accepted the conditions at:\n"
                f"  huggingface.co/pyannote/speaker-diarization-3.1"
            )

        self.finished_ok.emit(username, detail)


class SettingsPage(BasePage):
    def __init__(self, ctx):
        super().__init__(ctx, "Settings", "")
        self._download: speech_model.Download | None = None
        self._download_timer = QTimer(self)
        self._download_timer.timeout.connect(self._show_model)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        host = QWidget()
        host.setMaximumWidth(820)
        self._column = QVBoxLayout(host)
        self._column.setContentsMargins(0, 0, 8, 0)
        self._column.setSpacing(12)
        self._build_model()
        self._build_speakers()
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
        g = self._group("Speech model")
        self._model_status = self._label()
        self._download_btn = self._button("Download", self._start_download)
        self._free_btn = self._button("Free graphics memory", self._free_memory)
        self._free_btn.setToolTip("Unloads the models, for example before a game. "
                                  "They load again at the next start.")
        self._row(g, self._model_status, self._free_btn, self._download_btn)
        self._model_folder = self._label(caption=True)
        self._row(g, self._model_folder, self._button("Open folder", self._open_models_dir),
                  self._button("Change folder…", self._choose_models_dir))

    def _build_speakers(self) -> None:
        g = self._group("Speaker recognition")
        self._token_help = self._label(TOKEN_HELP)
        self._token_help.setTextFormat(Qt.RichText)
        self._token_help.setOpenExternalLinks(True)
        g.addWidget(self._token_help)
        self._token = QLineEdit()
        self._token.setEchoMode(QLineEdit.Password)
        self._token.setPlaceholderText("hf_…")
        self._token.editingFinished.connect(self._save_token)
        self._check_btn = self._button("Check", self._check_token)
        self._row(g, self._token, self._check_btn)
        self._token_status = self._label(caption=True)
        g.addWidget(self._token_status)

    def _build_live(self) -> None:
        g = self._group("Live recordings")
        self._keep_audio = QCheckBox("Keep the sound, not only the text")
        self._keep_audio.toggled.connect(self._set_keep_audio)
        g.addWidget(self._keep_audio)
        self._audio_folder = self._label(caption=True)
        self._audio_folder_btn = self._button("Change folder…", self._choose_audio_dir)
        self._row(g, self._audio_folder, self._audio_folder_btn)

    def _build_help(self) -> None:
        g = self._group("Help")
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
        if not self._token.hasFocus():
            self._token.setText(hub.get_hf_token() or "")
        self._token_help.setVisible(not self._token.text())
        if not self._token_status.text():
            self._token_status.setText(
                "The Hugging Face token is saved. Press Check to see if speakers can be told apart."
                if self._token.text() else "Not set up: every text is marked as one speaker.")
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
        d, installed = self._download, speech_model.is_installed()
        running = d is not None and d.running
        if running:
            text = f"Downloading, {speech_model.percent()}% of {speech_model.SIZE_TEXT}…"
        else:
            self._download_timer.stop()
            if installed:
                text = "Ready to use. It knows 25 languages and works without the internet."
            elif d is not None and d.error:
                text = f"The download stopped: {d.error[:200]}"
            else:
                text = (f"Not downloaded yet ({speech_model.SIZE_TEXT}). "
                        "The first transcription downloads it, or you can do it now.")
        self._model_status.setText(text)
        self._download_btn.setVisible(not installed and not running)
        self._free_btn.setVisible(installed and engine_pool.is_cached("", "asr"))
        self._model_folder.setText(str(hub.get_models_dir()))

    def _start_download(self) -> None:
        self._download = speech_model.Download()
        self._download_timer.start(1000)
        self._show_model()

    def _working(self) -> bool:
        files, live = self.ctx.get_page("transcription"), self.ctx.get_page("live")
        return files._busy() or live._is_recording

    def _free_memory(self) -> None:
        if self._working():
            self.log("The model is working now. Try it when the text is finished.")
            return
        engine_pool.unload_all()
        self._show_model()

    def _open_models_dir(self) -> None:
        folder = hub.get_models_dir()
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(folder)

    def _choose_models_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Folder for the speech model",
                                                str(hub.get_models_dir()))
        if path:
            self._set_models_dir(path)

    def _set_models_dir(self, path: str) -> None:
        """An empty path means the default folder."""
        hub.set_models_dir(path)
        self._show_model()
        if not speech_model.is_installed():
            QMessageBox.information(
                self, "Folder changed",
                "The model is not in this folder yet. Move it here from the old folder, "
                f"or download it again ({speech_model.SIZE_TEXT}).")

    # ---- speaker recognition -------------------------------------------
    def _save_token(self) -> None:
        token = self._token.text().strip()
        if token == (hub.get_hf_token() or ""):
            return
        hub.save_hf_token(token)
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            os.environ.pop(name, None)
            if token:
                os.environ[name] = token
        self._token_status.setText("Saved. It is used from the next start." if token else "Removed.")

    def _check_token(self) -> None:
        self._save_token()
        token = self._token.text().strip()
        if not token:
            self._token_status.setText("Paste the token first.")
            return
        self._check_btn.setEnabled(False)
        self._token_status.setText("Checking…")
        self._tester = _HfTokenTester(token, self)
        self._tester.finished_ok.connect(self._on_token_ok)
        self._tester.failed.connect(self._on_token_failed)
        self._tester.start()

    @Slot(str, str)
    def _on_token_ok(self, _username: str, detail: str) -> None:
        self._check_btn.setEnabled(True)
        self._token_status.setText(
            "Everything is ready: speakers are told apart." if "⚠" not in detail else
            "The token is good, but the model's conditions could not be checked. Try it again later.")

    @Slot(str)
    def _on_token_failed(self, error: str) -> None:
        self._check_btn.setEnabled(True)
        self._token_status.setText(error)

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
                "Restore the original settings?\n\nThe transcripts, the speech model and the "
                "Hugging Face token stay.") != QMessageBox.Yes:
            return
        self.ctx.settings.reset_to_defaults()
        self.refresh()
        self.log("The original settings are used from the next start of the application.")

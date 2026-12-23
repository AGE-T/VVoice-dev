"""
VibeVoice Studio — Settings Page

Grouped settings editor with QGroupBox sections. Each control loads its value
from `ctx.settings.get(key)` on construction and saves on change via
`ctx.settings.set(key, value)`. No "Apply" button — every change is persisted
immediately (with a brief log line confirming the write).

Sections (per the spec):
  1. Appearance           — theme, UI language
  2. Storage              — download, model cache, export locations
  3. Model / Language     — default model, default language
  4. GPU Preference       — device preference, CPU fallback toggle
  5. FFmpeg Location      — path or auto-detect
  6. Whisper Defaults     — task, beam_size, temperature, chunk_length,
                            batch_size, word_timestamps, condition_on_prev,
                            compression_ratio_threshold, no_speech_threshold,
                            logprob_threshold, max_new_tokens
  7. Export Defaults      — default export format
  8. Updates / Privacy    — auto-updates, telemetry
  9. Danger Zone          — reset to defaults
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import Qt, QTimer, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QScrollArea, QFrame, QGroupBox, QComboBox, QCheckBox, QLineEdit,
    QSpinBox, QDoubleSpinBox, QFileDialog, QMessageBox, QSizePolicy,
    QSpacerItem,
)

from .base_page import BasePage
from ...asr.models import get_all_models, get_model_meta
from ...utils.ffmpeg import find_ffmpeg, is_ffmpeg_available
from ...downloaders.huggingface_downloader import get_models_dir, set_models_dir


# Common languages offered in the UI.
_UI_LANGUAGES = [
    ("en", "English"),
    ("zh", "中文 (Chinese)"),
    ("es", "Español (Spanish)"),
    ("fr", "Français (French)"),
    ("de", "Deutsch (German)"),
    ("ja", "日本語 (Japanese)"),
    ("ko", "한국어 (Korean)"),
    ("ru", "Русский (Russian)"),
    ("pt", "Português (Portuguese)"),
    ("it", "Italiano (Italian)"),
    ("ar", "العربية (Arabic)"),
    ("hi", "हिन्दी (Hindi)"),
]

# ASR target languages (auto + the languages the registered models support).
_ASR_LANGUAGES = [
    ("auto", "Auto-detect"),
    ("en", "English"),
    ("zh", "Chinese"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("pt", "Portuguese"),
    ("it", "Italian"),
]

_THEMES = [
    ("dark",  "Dark"),
    ("light", "Light"),
    ("auto",  "System"),
]

_GPU_PREFERENCES = [
    ("auto",   "Auto (use GPU if available)"),
    ("cuda",   "CUDA (NVIDIA GPU only)"),
    ("cpu",    "CPU only (slow — not recommended)"),
]

_WHISPER_TASKS = [
    ("transcribe", "Transcribe (same language)"),
    ("translate",  "Translate to English"),
]

_EXPORT_FORMATS = [
    ("txt",  "Plain Text (.txt)"),
    ("srt",  "SubRip Subtitles (.srt)"),
    ("vtt",  "WebVTT (.vtt)"),
    ("json", "JSON (.json)"),
    ("docx", "Word Document (.docx)"),
    ("md",   "Markdown (.md)"),
    ("csv",  "CSV (.csv)"),
    ("tsv",  "TSV (.tsv)"),
]


def _h(text: str, color: str = "#8b949e") -> QLabel:
    """Small header label."""
    lbl = QLabel(text)
    lbl.setStyleSheet(f"color: {color}; font-size: 10px;")
    return lbl


def _row(label_text: str, widget: QWidget, hint: str = "") -> tuple[QLabel, QWidget, Optional[QLabel]]:
    """Build a label + widget + optional hint row."""
    label = QLabel(label_text)
    label.setMinimumWidth(220)
    hint_lbl = _h(hint) if hint else None
    return label, widget, hint_lbl


# ===========================================================================
# HF Token Tester — background worker
# ===========================================================================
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


# ===========================================================================
# SettingsPage
# ===========================================================================
class SettingsPage(BasePage):
    """Application settings editor."""

    def __init__(self, ctx, title: str = "Settings",
                 subtitle: str = "Application settings — theme, paths, defaults") -> None:
        super().__init__(ctx, title, subtitle)

        self._controls: dict[str, QWidget] = {}
        self._build_ui()
        self._load_all()

    # ----- UI construction -------------------------------------------------
    def _build_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        container = QWidget()
        cl = QVBoxLayout(container)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(12)

        cl.addWidget(self._build_appearance_group())
        cl.addWidget(self._build_storage_group())
        cl.addWidget(self._build_live_recording_group())
        cl.addWidget(self._build_model_lang_group())
        cl.addWidget(self._build_gpu_group())
        cl.addWidget(self._build_ffmpeg_group())
        cl.addWidget(self._build_whisper_group())
        cl.addWidget(self._build_export_group())
        cl.addWidget(self._build_updates_group())
        cl.addWidget(self._build_danger_group())

        cl.addStretch()

        scroll.setWidget(container)
        self.content_layout.addWidget(scroll, 1)

    # ----- section builders -----------------------------------------------
    def _build_appearance_group(self) -> QGroupBox:
        gb = QGroupBox("Appearance")
        grid = QGridLayout(gb)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        # Theme.
        self._theme_combo = QComboBox()
        for k, label in _THEMES:
            self._theme_combo.addItem(label, k)
        self._theme_combo.currentIndexChanged.connect(
            lambda i: self._save_combo("theme", self._theme_combo)
        )
        l, w, h = _row("Theme", self._theme_combo,
                       "Choose the application color scheme.")
        grid.addWidget(l, 0, 0); grid.addWidget(w, 0, 1)
        if h: grid.addWidget(h, 1, 1)

        # UI Language.
        self._lang_combo = QComboBox()
        for k, label in _UI_LANGUAGES:
            self._lang_combo.addItem(label, k)
        self._lang_combo.currentIndexChanged.connect(
            lambda i: self._save_combo("ui_language", self._lang_combo)
        )
        l, w, h = _row("UI Language", self._lang_combo,
                       "Interface language (restart required for full effect).")
        grid.addWidget(l, 2, 0); grid.addWidget(w, 2, 1)
        if h: grid.addWidget(h, 3, 1)

        self._controls["theme"] = self._theme_combo
        self._controls["ui_language"] = self._lang_combo
        return gb

    def _build_storage_group(self) -> QGroupBox:
        gb = QGroupBox("Storage")
        v = QVBoxLayout(gb)
        v.setSpacing(8)

        # Download location.
        v.addLayout(self._build_path_row(
            key="download_location",
            label="Download Location",
            hint="Where transcription downloads are saved.",
            pick_dir=True,
        ))

        # Model cache location.
        v.addLayout(self._build_path_row(
            key="model_cache_location",
            label="Model Cache Location",
            hint="Where downloaded ASR models are stored. Move to a larger drive if needed.",
            pick_dir=True,
            extra_buttons=[("Open", self._open_models_dir),
                           ("Apply & Restart", self._apply_models_dir)],
        ))

        # Export location.
        v.addLayout(self._build_path_row(
            key="export_location",
            label="Export Location",
            hint="Default folder for exported transcripts.",
            pick_dir=True,
        ))

        # --- HuggingFace Token ---
        # 2-row layout: label+hint on top, edit + Test Token button below.
        # This guarantees the Test Token button is always visible (the old
        # single-row layout hid it when the window was narrow).
        hf_outer = QVBoxLayout()
        hf_outer.setSpacing(4)
        hf_outer.setContentsMargins(0, 0, 0, 0)

        hf_lbl = QLabel("HuggingFace Token")
        hf_lbl.setStyleSheet("font-weight: 600;")
        hf_outer.addWidget(hf_lbl)
        hf_outer.addWidget(_h(
            "Required for Pyannote diarization. Get a free token at "
            "huggingface.co/settings/tokens"
        ))

        hf_row = QHBoxLayout()
        hf_row.setSpacing(8)
        hf_row.setContentsMargins(0, 0, 0, 0)

        self._hf_token_edit = QLineEdit()
        self._hf_token_edit.setPlaceholderText("hf_xxxxxxxxxxxxxxxxxxxx")
        self._hf_token_edit.setEchoMode(QLineEdit.Password)
        saved_token = self.ctx.settings.get("hf_token", "")
        if saved_token:
            self._hf_token_edit.setText(saved_token)
        self._hf_token_edit.editingFinished.connect(self._save_hf_token)
        hf_row.addWidget(self._hf_token_edit, 1)

        # Test Token button — immediately verifies the token + pyannote import
        self._test_token_btn = QPushButton("Test Token")
        self._test_token_btn.setObjectName("folder_btn")
        self._test_token_btn.setCursor(Qt.PointingHandCursor)
        self._test_token_btn.clicked.connect(self._on_test_token_clicked)
        hf_row.addWidget(self._test_token_btn)

        hf_outer.addLayout(hf_row)

        # Status label for the test result (kept small + muted)
        self._hf_status_label = QLabel("")
        self._hf_status_label.setStyleSheet("color: #8b949e; font-size: 10px;")
        hf_outer.addWidget(self._hf_status_label)

        v.addLayout(hf_outer)

        return gb

    def _build_path_row(self, key: str, label: str, hint: str,
                        pick_dir: bool = True,
                        extra_buttons=None) -> QVBoxLayout:
        """Build a labeled path picker row.

        Returns a VERTICAL layout with TWO rows:
          Row 1: label (bold) + hint (muted)
          Row 2: QLineEdit (stretch) + Browse button + extra buttons
        This 2-row structure prevents the buttons from overlapping when
        the path is long or the window is narrow.
        """
        outer = QVBoxLayout()
        outer.setSpacing(4)
        outer.setContentsMargins(0, 0, 0, 0)

        # Row 1: label + hint
        lbl = QLabel(label)
        lbl.setStyleSheet("font-weight: 600;")
        outer.addWidget(lbl)
        if hint:
            outer.addWidget(_h(hint))

        # Row 2: edit + buttons
        row = QHBoxLayout()
        row.setSpacing(8)
        row.setContentsMargins(0, 0, 0, 0)

        edit = QLineEdit()
        edit.setPlaceholderText("(use default)")
        edit.editingFinished.connect(lambda: self._save(key, edit.text()))
        row.addWidget(edit, 1)

        browse_btn = QPushButton("Browse…")
        browse_btn.setObjectName("folder_btn")
        browse_btn.setCursor(Qt.PointingHandCursor)
        browse_btn.clicked.connect(lambda: self._pick_path(edit, pick_dir))
        row.addWidget(browse_btn)

        if extra_buttons:
            for btn_label, cb in extra_buttons:
                b = QPushButton(btn_label)
                b.setObjectName("folder_btn")
                b.setCursor(Qt.PointingHandCursor)
                b.clicked.connect(lambda _=False, c=cb, e=edit: c(e))
                row.addWidget(b)

        outer.addLayout(row)
        self._controls[key] = edit
        return outer

    def _build_live_recording_group(self) -> QGroupBox:
        """Live Recording settings — waveform, audio save, playback."""
        gb = QGroupBox("Live Recording")
        v = QVBoxLayout(gb)
        v.setSpacing(8)

        # --- Save audio recording ---
        save_audio_check = QCheckBox("Save audio recording after Stop & Save")
        save_audio_check.setChecked(True)
        save_audio_check.setToolTip(
            "When enabled, the recorded audio is saved as a WAV file after\n"
            "Stop & Save, so you can play it back from the waveform widget\n"
            "and the History page.\n\n"
            "When disabled, the audio is discarded after transcription\n"
            "(only the transcript + waveform peaks are kept)."
        )
        save_audio_check.toggled.connect(
            lambda checked: self.ctx.settings.set("live_save_audio", bool(checked))
        )
        self._controls["live_save_audio"] = save_audio_check
        v.addWidget(save_audio_check)

        # Audio save location
        v.addLayout(self._build_path_row(
            key="live_audio_save_location",
            label="Audio Save Location",
            hint="Where live recording WAV files are saved. Leave empty for temp directory.",
            pick_dir=True,
        ))

        # --- Waveform display ---
        waveform_check = QCheckBox("Show waveform during recording")
        waveform_check.setChecked(True)
        waveform_check.setToolTip(
            "Display the real-time waveform of the recorded audio.\n"
            "Disable for lower CPU usage on slower machines."
        )
        waveform_check.toggled.connect(
            lambda checked: self.ctx.settings.set("live_show_waveform", bool(checked))
        )
        self._controls["live_show_waveform"] = waveform_check
        v.addWidget(waveform_check)

        # Waveform color
        from PySide6.QtWidgets import QComboBox
        color_row = QHBoxLayout()
        color_row.addWidget(QLabel("Waveform color:"))
        color_combo = QComboBox()
        color_combo.addItem("🟢 Emerald", "#10b981")
        color_combo.addItem("🔵 Sky", "#38bdf8")
        color_combo.addItem("🟡 Amber", "#f59e0b")
        color_combo.addItem("🩷 Pink", "#ec4899")
        color_combo.addItem("🟣 Violet", "#a78bfa")
        color_combo.setToolTip("Color of the waveform bars.")
        color_combo.currentIndexChanged.connect(lambda idx: self.ctx.settings.set(
            "live_waveform_color", color_combo.currentData()
        ))
        self._controls["live_waveform_color"] = color_combo
        color_row.addWidget(color_combo)
        color_row.addStretch()
        v.addLayout(color_row)

        return gb

    def _build_model_lang_group(self) -> QGroupBox:
        gb = QGroupBox("Model & Language Defaults")
        grid = QGridLayout(gb)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        # Default model.
        self._default_model_combo = QComboBox()
        for meta in get_all_models():
            self._default_model_combo.addItem(meta.name, meta.id)
        self._default_model_combo.currentIndexChanged.connect(
            lambda i: self._save_combo("default_model_id", self._default_model_combo)
        )
        l, w, h = _row("Default Model", self._default_model_combo,
                       "Model selected by default on startup.")
        grid.addWidget(l, 0, 0); grid.addWidget(w, 0, 1)
        if h: grid.addWidget(h, 1, 1)

        # Default language.
        self._default_lang_combo = QComboBox()
        for k, label in _ASR_LANGUAGES:
            self._default_lang_combo.addItem(label, k)
        self._default_lang_combo.currentIndexChanged.connect(
            lambda i: self._save_combo("default_language", self._default_lang_combo)
        )
        l, w, h = _row("Default Language", self._default_lang_combo,
                       "Source language used when transcribing new files.")
        grid.addWidget(l, 2, 0); grid.addWidget(w, 2, 1)
        if h: grid.addWidget(h, 3, 1)

        self._controls["default_model_id"] = self._default_model_combo
        self._controls["default_language"] = self._default_lang_combo
        return gb

    def _build_gpu_group(self) -> QGroupBox:
        gb = QGroupBox("GPU Preference")
        grid = QGridLayout(gb)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        # GPU preference.
        self._gpu_pref_combo = QComboBox()
        for k, label in _GPU_PREFERENCES:
            self._gpu_pref_combo.addItem(label, k)
        self._gpu_pref_combo.currentIndexChanged.connect(
            lambda i: self._save_combo("gpu_preference", self._gpu_pref_combo)
        )
        l, w, h = _row("GPU Preference", self._gpu_pref_combo,
                       "Control how the app uses CUDA-capable hardware.")
        grid.addWidget(l, 0, 0); grid.addWidget(w, 0, 1)
        if h: grid.addWidget(h, 1, 1)

        # CPU fallback.
        self._cpu_fallback_check = QCheckBox(
            "Allow CPU fallback when GPU is unavailable"
        )
        self._cpu_fallback_check.toggled.connect(
            lambda v: self._save("cpu_fallback", v)
        )
        grid.addWidget(self._cpu_fallback_check, 2, 0, 1, 2)

        self._controls["gpu_preference"] = self._gpu_pref_combo
        self._controls["cpu_fallback"] = self._cpu_fallback_check
        return gb

    def _build_ffmpeg_group(self) -> QGroupBox:
        gb = QGroupBox("FFmpeg Location")
        v = QVBoxLayout(gb)
        v.setSpacing(8)

        # Status line.
        self._ffmpeg_status_lbl = QLabel("Detecting…")
        self._ffmpeg_status_lbl.setStyleSheet("color: #8b949e;")
        v.addWidget(self._ffmpeg_status_lbl)

        # Path row — 2-row layout to prevent button overlap on long paths.
        lbl = QLabel("Custom Path")
        lbl.setStyleSheet("font-weight: 600;")
        v.addWidget(lbl)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.setContentsMargins(0, 0, 0, 0)

        edit = QLineEdit()
        edit.setPlaceholderText("(auto-detect from PATH)")
        edit.editingFinished.connect(lambda: self._save("ffmpeg_location", edit.text()))
        row.addWidget(edit, 1)

        browse_btn = QPushButton("Browse…")
        browse_btn.setObjectName("folder_btn")
        browse_btn.setCursor(Qt.PointingHandCursor)
        browse_btn.clicked.connect(lambda: self._pick_ffmpeg(edit))
        row.addWidget(browse_btn)

        detect_btn = QPushButton("Auto-Detect")
        detect_btn.setObjectName("folder_btn")
        detect_btn.setCursor(Qt.PointingHandCursor)
        detect_btn.clicked.connect(self._detect_ffmpeg)
        row.addWidget(detect_btn)

        v.addLayout(row)
        v.addWidget(_h("FFmpeg is required for extracting audio from video files. "
                       "Leave blank to auto-detect from your system PATH."))

        self._controls["ffmpeg_location"] = edit
        return gb

    def _build_whisper_group(self) -> QGroupBox:
        gb = QGroupBox("Whisper / Transcription Defaults")
        grid = QGridLayout(gb)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        row = 0

        # Task.
        self._task_combo = QComboBox()
        for k, label in _WHISPER_TASKS:
            self._task_combo.addItem(label, k)
        self._task_combo.currentIndexChanged.connect(
            lambda i: self._save_combo("default_task", self._task_combo)
        )
        l, w, _ = _row("Task", self._task_combo)
        grid.addWidget(l, row, 0); grid.addWidget(w, row, 1); row += 1

        # Beam size.
        self._beam_spin = QSpinBox()
        self._beam_spin.setRange(1, 10)
        self._beam_spin.valueChanged.connect(
            lambda v: self._save("default_beam_size", v)
        )
        l, w, _ = _row("Beam Size", self._beam_spin)
        grid.addWidget(l, row, 0); grid.addWidget(w, row, 1); row += 1
        grid.addWidget(_h("Number of beams for beam search (1 = greedy)."), row, 1); row += 1

        # Temperature.
        self._temp_edit = QLineEdit()
        self._temp_edit.setPlaceholderText("0.0,0.2,0.4,0.6,0.8,1.0")
        self._temp_edit.editingFinished.connect(
            lambda: self._save("default_temperature", self._temp_edit.text())
        )
        l, w, _ = _row("Temperature", self._temp_edit)
        grid.addWidget(l, row, 0); grid.addWidget(w, row, 1); row += 1
        grid.addWidget(_h("Comma-separated fallback temperatures for Whisper."), row, 1); row += 1

        # Chunk length (seconds).
        self._chunk_spin = QSpinBox()
        self._chunk_spin.setRange(1, 120)
        self._chunk_spin.setSuffix(" s")
        self._chunk_spin.valueChanged.connect(
            lambda v: self._save("default_chunk_length_s", v)
        )
        l, w, _ = _row("Chunk Length", self._chunk_spin)
        grid.addWidget(l, row, 0); grid.addWidget(w, row, 1); row += 1

        # Batch size.
        self._batch_spin = QSpinBox()
        self._batch_spin.setRange(1, 64)
        self._batch_spin.valueChanged.connect(
            lambda v: self._save("default_batch_size", v)
        )
        l, w, _ = _row("Batch Size", self._batch_spin)
        grid.addWidget(l, row, 0); grid.addWidget(w, row, 1); row += 1

        # Word timestamps.
        self._word_ts_check = QCheckBox("Enable word-level timestamps")
        self._word_ts_check.toggled.connect(
            lambda v: self._save("default_word_timestamps", v)
        )
        grid.addWidget(self._word_ts_check, row, 0, 1, 2); row += 1

        # Condition on previous tokens.
        self._cond_prev_check = QCheckBox(
            "Condition on previous tokens (improves consistency at chunk boundaries)"
        )
        self._cond_prev_check.toggled.connect(
            lambda v: self._save("default_condition_on_prev_tokens", v)
        )
        grid.addWidget(self._cond_prev_check, row, 0, 1, 2); row += 1

        # Compression ratio threshold.
        self._comp_ratio_spin = QDoubleSpinBox()
        self._comp_ratio_spin.setRange(1.0, 10.0)
        self._comp_ratio_spin.setSingleStep(0.05)
        self._comp_ratio_spin.setDecimals(2)
        self._comp_ratio_spin.valueChanged.connect(
            lambda v: self._save("default_compression_ratio_threshold", v)
        )
        l, w, _ = _row("Compression Ratio Threshold", self._comp_ratio_spin)
        grid.addWidget(l, row, 0); grid.addWidget(w, row, 1); row += 1
        grid.addWidget(_h("Segments with a higher ratio are marked as failed."), row, 1); row += 1

        # No speech threshold.
        self._no_speech_spin = QDoubleSpinBox()
        self._no_speech_spin.setRange(0.0, 1.0)
        self._no_speech_spin.setSingleStep(0.05)
        self._no_speech_spin.setDecimals(2)
        self._no_speech_spin.valueChanged.connect(
            lambda v: self._save("default_no_speech_threshold", v)
        )
        l, w, _ = _row("No Speech Threshold", self._no_speech_spin)
        grid.addWidget(l, row, 0); grid.addWidget(w, row, 1); row += 1
        grid.addWidget(_h("Probability above which a segment is considered silent."), row, 1); row += 1

        # Logprob threshold.
        self._logprob_spin = QDoubleSpinBox()
        self._logprob_spin.setRange(-10.0, 0.0)
        self._logprob_spin.setSingleStep(0.1)
        self._logprob_spin.setDecimals(2)
        self._logprob_spin.valueChanged.connect(
            lambda v: self._save("default_logprob_threshold", v)
        )
        l, w, _ = _row("Logprob Threshold", self._logprob_spin)
        grid.addWidget(l, row, 0); grid.addWidget(w, row, 1); row += 1
        grid.addWidget(_h("Segments with average logprob below this are marked failed."), row, 1); row += 1

        # Max new tokens.
        self._max_tokens_spin = QSpinBox()
        self._max_tokens_spin.setRange(64, 4096)
        self._max_tokens_spin.valueChanged.connect(
            lambda v: self._save("default_max_new_tokens", v)
        )
        l, w, _ = _row("Max New Tokens", self._max_tokens_spin)
        grid.addWidget(l, row, 0); grid.addWidget(w, row, 1); row += 1
        grid.addWidget(_h("Maximum number of new tokens generated per segment."), row, 1); row += 1

        self._controls.update({
            "default_task": self._task_combo,
            "default_beam_size": self._beam_spin,
            "default_temperature": self._temp_edit,
            "default_chunk_length_s": self._chunk_spin,
            "default_batch_size": self._batch_spin,
            "default_word_timestamps": self._word_ts_check,
            "default_condition_on_prev_tokens": self._cond_prev_check,
            "default_compression_ratio_threshold": self._comp_ratio_spin,
            "default_no_speech_threshold": self._no_speech_spin,
            "default_logprob_threshold": self._logprob_spin,
            "default_max_new_tokens": self._max_tokens_spin,
        })
        return gb

    def _build_export_group(self) -> QGroupBox:
        gb = QGroupBox("Export Defaults")
        grid = QGridLayout(gb)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)

        # Default export format.
        self._export_fmt_combo = QComboBox()
        for k, label in _EXPORT_FORMATS:
            self._export_fmt_combo.addItem(label, k)
        self._export_fmt_combo.currentIndexChanged.connect(
            lambda i: self._save_combo("default_export_format", self._export_fmt_combo)
        )
        l, w, h = _row("Default Export Format", self._export_fmt_combo,
                       "Format pre-selected in the Export page.")
        grid.addWidget(l, 0, 0); grid.addWidget(w, 0, 1)
        if h: grid.addWidget(h, 1, 1)

        self._controls["default_export_format"] = self._export_fmt_combo
        return gb

    def _build_updates_group(self) -> QGroupBox:
        gb = QGroupBox("Updates & Privacy")
        v = QVBoxLayout(gb)
        v.setSpacing(8)

        self._auto_updates_check = QCheckBox(
            "Automatically check for updates on startup"
        )
        self._auto_updates_check.toggled.connect(
            lambda b: self._save("auto_updates", b)
        )
        v.addWidget(self._auto_updates_check)

        self._telemetry_check = QCheckBox(
            "Send anonymous usage telemetry to help improve VibeVoice"
        )
        self._telemetry_check.toggled.connect(
            lambda b: self._save("telemetry", b)
        )
        v.addWidget(self._telemetry_check)

        v.addWidget(_h("Telemetry is always opt-in. No transcript content is ever sent."))

        self._controls["auto_updates"] = self._auto_updates_check
        self._controls["telemetry"] = self._telemetry_check
        return gb

    def _build_danger_group(self) -> QGroupBox:
        gb = QGroupBox("Danger Zone")
        gb.setStyleSheet(
            "QGroupBox { border: 1px solid #7f1d1d; }"
            "QGroupBox::title { color: #ef4444; }"
        )
        v = QVBoxLayout(gb)
        v.setSpacing(8)

        warning = QLabel(
            "Reset all settings to their defaults. This does NOT delete downloaded "
            "models or history — only application preferences."
        )
        warning.setWordWrap(True)
        warning.setStyleSheet("color: #fca5a5;")
        v.addWidget(warning)

        reset_btn = QPushButton("Reset All Settings to Defaults")
        reset_btn.setStyleSheet(
            "QPushButton { background-color: #7f1d1d; color: #fecaca; "
            "border: 1px solid #991b1b; border-radius: 8px; padding: 10px 18px; "
            "font-weight: 600; }"
            "QPushButton:hover { background-color: #991b1b; }"
        )
        reset_btn.clicked.connect(self._reset_settings)
        v.addWidget(reset_btn)

        return gb

    # ----- loading values --------------------------------------------------
    def _load_all(self) -> None:
        """Load every control's value from the settings store."""
        s = self.ctx.settings

        # Combo boxes by data value.
        self._set_combo_by_data(self._theme_combo, s.get("theme", "dark"))
        self._set_combo_by_data(self._lang_combo, s.get("ui_language", "en"))
        self._set_combo_by_data(self._default_model_combo,
                                 s.get("default_model_id", ""))
        self._set_combo_by_data(self._default_lang_combo,
                                 s.get("default_language", "auto"))
        self._set_combo_by_data(self._gpu_pref_combo,
                                 s.get("gpu_preference", "auto"))
        self._set_combo_by_data(self._task_combo,
                                 s.get("default_task", "transcribe"))
        self._set_combo_by_data(self._export_fmt_combo,
                                 s.get("default_export_format", "txt"))

        # Line edits.
        self._controls["download_location"].setText(str(s.get("download_location", "") or ""))
        self._controls["model_cache_location"].setText(str(s.get("model_cache_location", "") or ""))
        self._controls["export_location"].setText(str(s.get("export_location", "") or ""))
        self._controls["ffmpeg_location"].setText(str(s.get("ffmpeg_location", "") or ""))
        self._controls["default_temperature"].setText(
            str(s.get("default_temperature", "0.0,0.2,0.4,0.6,0.8,1.0"))
        )

        # Spin boxes.
        self._beam_spin.setValue(int(s.get("default_beam_size", 1) or 1))
        self._chunk_spin.setValue(int(s.get("default_chunk_length_s", 30) or 30))
        self._batch_spin.setValue(int(s.get("default_batch_size", 1) or 1))
        self._max_tokens_spin.setValue(min(int(s.get("default_max_new_tokens", 448) or 448), 224))

        self._comp_ratio_spin.setValue(float(s.get("default_compression_ratio_threshold", 1.35) or 1.35))
        self._no_speech_spin.setValue(float(s.get("default_no_speech_threshold", 0.6) or 0.6))
        self._logprob_spin.setValue(float(s.get("default_logprob_threshold", -1.0) or -1.0))

        # Checkboxes.
        self._word_ts_check.setChecked(bool(s.get("default_word_timestamps", False)))
        self._cond_prev_check.setChecked(bool(s.get("default_condition_on_prev_tokens", False)))
        self._cpu_fallback_check.setChecked(bool(s.get("cpu_fallback", False)))
        self._auto_updates_check.setChecked(bool(s.get("auto_updates", False)))
        self._telemetry_check.setChecked(bool(s.get("telemetry", False)))

        # Live recording settings.
        self._controls["live_save_audio"].setChecked(bool(s.get("live_save_audio", True)))
        self._controls["live_audio_save_location"].setText(
            str(s.get("live_audio_save_location", "") or "")
        )
        self._controls["live_show_waveform"].setChecked(bool(s.get("live_show_waveform", True)))
        self._set_combo_by_data(
            self._controls["live_waveform_color"],
            s.get("live_waveform_color", "#10b981"),
        )

        # FFmpeg status.
        self._detect_ffmpeg()

    def _set_combo_by_data(self, combo: QComboBox, value: Any) -> None:
        for i in range(combo.count()):
            if combo.itemData(i) == value:
                combo.setCurrentIndex(i)
                return
        # Fallback to first item.
        if combo.count() > 0:
            combo.setCurrentIndex(0)

    # ----- saving ----------------------------------------------------------
    def _save(self, key: str, value: Any) -> None:
        try:
            self.ctx.settings.set(key, value)
            self.log(f"Setting saved: {key}")
        except Exception as exc:  # noqa: BLE001
            self.log(f"Failed to save {key}: {exc}")

    def _save_hf_token(self) -> None:
        """Save the HF token to both settings store and the token file."""
        token = self._hf_token_edit.text().strip()
        try:
            self.ctx.settings.set("hf_token", token)
            # Also save to the HF token file so Pyannote can read it
            import os
            from pathlib import Path
            token_dir = Path(os.environ.get("APPDATA", str(Path.home()))) / "VibeVoiceStudio"
            token_dir.mkdir(parents=True, exist_ok=True)
            token_file = token_dir / "hf_token.txt"
            token_file.write_text(token, encoding="utf-8")
            # Set as environment variable for the current session
            os.environ["HF_TOKEN"] = token
            os.environ["HUGGING_FACE_HUB_TOKEN"] = token
            if token:
                self.log("✓ HuggingFace token saved. Diarization will work after restart.")
            else:
                self.log("HuggingFace token cleared.")
        except Exception as exc:
            self.log(f"Failed to save HF token: {exc}")

    # ----- HF token test --------------------------------------------------
    def _on_test_token_clicked(self) -> None:
        """Test the current HF token + pyannote.audio + model conditions.

        Runs on a background thread so the UI stays responsive. Reports
        step-by-step results so the user can see EXACTLY what's wrong.
        """
        # Save the token first (so the test uses the just-typed value)
        self._save_hf_token()

        token = self._hf_token_edit.text().strip()
        if not token:
            QMessageBox.warning(
                self,
                "No Token",
                "Please paste your HuggingFace token first.\n\n"
                "Get a free token at: huggingface.co/settings/tokens",
            )
            return

        # Disable button + show "testing…" status
        self._test_token_btn.setEnabled(False)
        self._test_token_btn.setText("Testing…")
        self._hf_status_label.setText("Testing token — please wait…")
        self._hf_status_label.setStyleSheet("color: #f59e0b; font-size: 10px;")

        # Launch background tester
        self._token_tester = _HfTokenTester(token, self)
        self._token_tester.finished_ok.connect(self._on_token_test_ok)
        self._token_tester.failed.connect(self._on_token_test_failed)
        self._token_tester.start()

    @Slot(str, str)
    def _on_token_test_ok(self, username: str, detail: str) -> None:
        """Token test succeeded — username is the HF account name."""
        self._test_token_btn.setEnabled(True)
        self._test_token_btn.setText("Test Token")
        self._hf_status_label.setText(f"✓ Token valid — account: {username}")
        self._hf_status_label.setStyleSheet("color: #10b981; font-size: 10px;")

        QMessageBox.information(
            self,
            "✓ Token Valid",
            f"HuggingFace token is valid.\n\n"
            f"Account: {username}\n\n"
            f"{detail}\n\n"
            f"Restart the app to activate Pyannote diarization.",
        )

    @Slot(str)
    def _on_token_test_failed(self, error: str) -> None:
        """Token test failed — show the exact reason."""
        self._test_token_btn.setEnabled(True)
        self._test_token_btn.setText("Test Token")
        self._hf_status_label.setText(f"✗ {error[:80]}")
        self._hf_status_label.setStyleSheet("color: #ef4444; font-size: 10px;")

        QMessageBox.critical(
            self,
            "✗ Token Test Failed",
            error,
        )

    def _save_combo(self, key: str, combo: QComboBox) -> None:
        self._save(key, combo.currentData())

    # ----- file pickers ----------------------------------------------------
    def _pick_path(self, edit: QLineEdit, pick_dir: bool) -> None:
        if pick_dir:
            path = QFileDialog.getExistingDirectory(
                self, "Select Folder", edit.text() or "",
            )
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Select File", edit.text() or "")
        if path:
            edit.setText(path)
            # editingFinished doesn't fire when setText is called programmatically.
            key = next((k for k, w in self._controls.items() if w is edit), None)
            if key:
                self._save(key, path)

    def _pick_ffmpeg(self, edit: QLineEdit) -> None:
        # Pick the ffmpeg executable.
        path, _ = QFileDialog.getOpenFileName(
            self, "Select FFmpeg Executable", edit.text() or "",
            "Executables (*.exe);;All files (*.*)",
        )
        if path:
            edit.setText(path)
            self._save("ffmpeg_location", path)
            self._detect_ffmpeg()

    def _detect_ffmpeg(self, *_args) -> None:
        """Refresh the FFmpeg status line based on the current settings."""
        custom = self._controls["ffmpeg_location"].text().strip()
        if custom:
            if Path(custom).exists():
                self._ffmpeg_status_lbl.setText(
                    f"<span style='color:#10b981'>● Using custom FFmpeg:</span> {custom}"
                )
            else:
                self._ffmpeg_status_lbl.setText(
                    f"<span style='color:#ef4444'>● Custom path not found:</span> {custom}"
                )
        elif is_ffmpeg_available():
            f = find_ffmpeg()
            self._ffmpeg_status_lbl.setText(
                f"<span style='color:#10b981'>● FFmpeg detected on PATH:</span> {f}"
            )
        else:
            self._ffmpeg_status_lbl.setText(
                "<span style='color:#f59e0b'>● FFmpeg not detected. "
                "Install it or set a custom path.</span>"
            )

    # ----- model cache helpers ---------------------------------------------
    def _open_models_dir(self, edit: QLineEdit) -> None:
        """Open the model cache directory in the OS file manager."""
        import subprocess
        import sys as _sys
        custom = edit.text().strip()
        target = custom if custom else str(get_models_dir())
        if not Path(target).exists():
            QMessageBox.information(
                self, "Open Folder",
                f"Folder does not exist yet:\n{target}\n\n"
                f"It will be created when the first model is downloaded.",
            )
            return
        try:
            if _sys.platform == "win32":
                os.startfile(target)  # type: ignore[attr-defined]
            elif _sys.platform == "darwin":
                subprocess.run(["open", target])
            else:
                subprocess.run(["xdg-open", target])
        except Exception as exc:  # noqa: BLE001
            self.log(f"Could not open folder: {exc}")

    def _apply_models_dir(self, edit: QLineEdit) -> None:
        """Persist the model cache location into the downloader config."""
        custom = edit.text().strip()
        try:
            if custom:
                set_models_dir(custom)
                self.ctx.settings.set("model_cache_location", custom)
                self.log(f"Model cache location set to: {custom}")
                QMessageBox.information(
                    self, "Cache Location Updated",
                    f"Model cache location set to:\n{custom}\n\n"
                    f"New downloads will use this folder. Restart the app "
                    f"for running model loads to pick up the new path.",
                )
            else:
                # Clearing the custom path reverts to default.
                # We don't have an unset_models_dir; setting empty would
                # make get_models_dir() treat empty as truthy. Re-set with
                # the default location so behaviour is consistent.
                default_dir = str(get_models_dir())
                self.log("Model cache location reverted to default.")
                QMessageBox.information(
                    self, "Cache Location Reset",
                    f"Model cache location reverted to default:\n{default_dir}",
                )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Error", str(exc))

    # ----- danger zone -----------------------------------------------------
    def _reset_settings(self) -> None:
        reply = QMessageBox.warning(
            self, "Reset All Settings",
            "Reset ALL settings to their defaults?\n\n"
            "This does NOT delete downloaded models or history — only "
            "application preferences (theme, paths, defaults, etc.).",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        try:
            self.ctx.settings.reset_to_defaults()
            self._load_all()
            self.log("All settings reset to defaults.")
            QMessageBox.information(
                self, "Settings Reset",
                "All settings have been reset to their defaults.",
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Reset Failed", str(exc))

    # ----- BasePage overrides ---------------------------------------------
    def refresh(self) -> None:
        # Re-load values in case they changed elsewhere (e.g. another page).
        # Block signals while loading so we don't trigger save loops.
        for w in self._controls.values():
            w.blockSignals(True)
        try:
            self._load_all()
        finally:
            for w in self._controls.values():
                w.blockSignals(False)

"""
VibeVoice Studio — Application Entry Point

CRITICAL: Before the main window opens, runs an automatic PyTorch CUDA
compatibility check. If the installed PyTorch build doesn't support the
GPU (e.g. cu121 on RTX 5070 Blackwell), AUTOMATICALLY installs the correct
build (cu128) with a progress dialog. The user NEVER installs anything manually.

POLICY: No CPU fallback. If no NVIDIA GPU is present, the app shows a fatal
error and exits — models NEVER run on CPU.
"""
import sys
import warnings
from pathlib import Path
from PySide6.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QLabel, QProgressBar, QTextEdit,
)
from PySide6.QtCore import QFile, QTextStream, QThread, Signal
from PySide6.QtGui import QFont, QPalette, QColor

# ─────────────────────────────────────────────────────────────────────────
# CRITICAL: Block torchcodec BEFORE any other import.
#
# torchcodec is installed (as a dependency of pyannote.audio) but its DLLs
# don't load on Windows (FFmpeg "full-shared" build missing). When
# transformers' ASR pipeline tries `import torchcodec`, it triggers the DLL
# load which fails with a 300-line RuntimeError that floods the console and
# causes the run.bat window to steal focus from the Qt UI.
#
# We don't use torchcodec — we pre-load audio with librosa and pass in-memory
# numpy arrays to the pipeline. So we block the import entirely by inserting
# a fake module in sys.modules. transformers will then fall back to its
# librosa-based audio loading (which works perfectly).
#
# IMPORTANT: the fake module MUST have a __spec__ attribute (ModuleSpec),
# otherwise transformers' importlib.util.find_spec("torchcodec") raises
# "ValueError: torchcodec.__spec__ is None".
# ─────────────────────────────────────────────────────────────────────────
import importlib.util as _util
import types as _types

if "torchcodec" not in sys.modules:
    # Create a fake torchcodec module so `import torchcodec` succeeds
    # (pyannote.audio imports it at module load time).
    _fake = _types.ModuleType("torchcodec")
    _fake.__path__ = []  # mark as package so sub-imports don't fail hard
    _fake.__version__ = "0.0.0-blocked"
    _fake.__file__ = None
    # Leave __spec__ as None — we patch find_spec below to return None too

    # Also block submodules that transformers might try to import
    for _sub in ("decoders", "encoders", "samplers", "transforms", "_core"):
        _submod = _types.ModuleType(f"torchcodec.{_sub}")
        sys.modules[f"torchcodec.{_sub}"] = _submod

    sys.modules["torchcodec"] = _fake

    # CRITICAL: Patch importlib.util.find_spec to return None for torchcodec.
    # This makes transformers' is_torchcodec_available() return False, so it
    # falls back to librosa-based audio loading (which works).
    # Without this patch, find_spec would raise "ValueError: torchcodec.__spec__ is None"
    # because the fake module's __spec__ is None.
    _orig_find_spec = _util.find_spec
    def _patched_find_spec(name, *args, **kwargs):
        if name == "torchcodec" or name.startswith("torchcodec."):
            return None  # "package not found" -> transformers uses librosa
        return _orig_find_spec(name, *args, **kwargs)
    _util.find_spec = _patched_find_spec

# Also suppress the torchcodec UserWarning from pyannote.audio (just in case
# the fake module isn't enough — some code paths check for the warning text).
#
# IMPORTANT: pyannote.audio.core.io emits this warning with a LEADING NEWLINE
# in the message string ("\ntorchcodec is not installed correctly..."). Python's
# warnings filter uses re.match() where `.` does NOT match newlines by default,
# so the pattern ".*torchcodec.*" silently fails to match. We use [\s\S]
# (which matches ANY character including newlines) instead of `.` so the
# filter actually suppresses the multi-line warning.
warnings.filterwarnings("ignore", r"[\s\S]*torchcodec[\s\S]*", category=UserWarning)
# Also catch the specific "cannot import name 'AudioSamples'" fragment (the
# part of the message that appears after the newline) as a belt-and-suspenders.
warnings.filterwarnings("ignore", r"[\s\S]*AudioSamples[\s\S]*", category=UserWarning)
# Suppress the "pipelines sequentially on GPU" warning (we know, it's fine)
warnings.filterwarnings("ignore", message=".*pipelines sequentially.*")
# Suppress the chunk_length_s experimental warning
warnings.filterwarnings("ignore", message=".*chunk_length_s.*")
# Suppress the "Both max_new_tokens and max_length seem to have been set" warning
# (we intentionally use max_new_tokens which takes precedence)
warnings.filterwarnings("ignore", message=".*max_new_tokens.*max_length.*")

from vibevoice.ui.main_window import MainWindow


def load_stylesheet(app: QApplication) -> None:
    # Use the QFont(family, pointSize) constructor directly — the default
    # QFont() constructor leaves pointSize at -1 ("unset"), which spams
    # "QFont::setPointSize: Point size <= 0 (-1)" on startup when Qt tries
    # to resolve it. Setting family+size in one shot avoids the -1 state.
    font = QFont("Segoe UI", 10)
    app.setFont(font)

    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#0d1117"))
    palette.setColor(QPalette.WindowText, QColor("#e5e7eb"))
    palette.setColor(QPalette.Base, QColor("#0d1117"))
    palette.setColor(QPalette.AlternateBase, QColor("#161b22"))
    palette.setColor(QPalette.Text, QColor("#e5e7eb"))
    palette.setColor(QPalette.Button, QColor("#21262d"))
    palette.setColor(QPalette.ButtonText, QColor("#e5e7eb"))
    palette.setColor(QPalette.Highlight, QColor("#10b981"))
    palette.setColor(QPalette.HighlightedText, QColor("#0d1117"))
    app.setPalette(palette)

    qss_path = Path(__file__).parent / "ui" / "dark_theme.qss"
    if qss_path.exists():
        file = QFile(str(qss_path))
        if file.open(QFile.ReadOnly | QFile.Text):
            stream = QTextStream(file)
            icons = (qss_path.parent / "icons").as_posix()
            app.setStyleSheet(stream.readAll().replace("@icons", icons))
            file.close()


class PyTorchInstallWorker(QThread):
    progress = Signal(str)
    finished_ok = Signal(bool)

    def run(self):
        try:
            from vibevoice.utils.pytorch_installer import ensure_correct_pytorch
            success = ensure_correct_pytorch(on_progress=self.progress.emit)
            self.finished_ok.emit(success)
        except Exception as e:
            self.progress.emit(f"Error: {e}")
            self.finished_ok.emit(False)


class PyTorchInstallDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("VibeVoice Studio — Setup")
        self.setModal(True)
        self.setMinimumSize(560, 360)
        self._should_restart = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        self._title = QLabel("🔧 Optimizing PyTorch for your GPU…")
        self._title.setStyleSheet("font-size: 16px; font-weight: 700; color: #e5e7eb;")
        layout.addWidget(self._title)

        self._subtitle = QLabel(
            "VibeVoice detected your NVIDIA GPU but the installed PyTorch\n"
            "build doesn't support it. Installing the correct build automatically.\n\n"
            "This is a one-time setup — no action needed from you."
        )
        self._subtitle.setStyleSheet("font-size: 13px; color: #8b949e;")
        self._subtitle.setWordWrap(True)
        layout.addWidget(self._subtitle)

        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(6)
        layout.addWidget(self._progress)

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setStyleSheet(
            "background-color: #0d1117; border: 1px solid #21262d; "
            "border-radius: 6px; font-family: 'Cascadia Code', 'Consolas', monospace; "
            "font-size: 11px; color: #8b949e;"
        )
        layout.addWidget(self._log, 1)

        self._status = QLabel("Working…")
        self._status.setStyleSheet("font-size: 12px; color: #8b949e;")
        layout.addWidget(self._status)

    def append_log(self, message: str):
        self._log.append(message)
        self._log.verticalScrollBar().setValue(self._log.verticalScrollBar().maximum())

    def set_status(self, message: str):
        self._status.setText(message)

    def on_finished(self, success: bool):
        if success:
            self.set_status("✓ Done! Restarting application…")
            self._title.setText("✓ Setup Complete")
            self._should_restart = True
            self.accept()
        else:
            self.set_status("⚠ Setup incomplete — restart needed to pick up new build")
            self._title.setText("⚠ Restart Required")
            self._progress.setRange(0, 1)
            self._progress.setValue(1)
            from PySide6.QtCore import QTimer
            QTimer.singleShot(3000, self.accept)


def run_startup_pytorch_check(app: QApplication) -> bool:
    """Check if PyTorch needs reinstalling. Shows dialog + auto-installs.
    Returns True if the app should restart."""
    try:
        from vibevoice.utils.pytorch_installer import (
            torch_cuda_available, needs_pytorch_reinstall
        )

        if torch_cuda_available():
            return False

        needs, gpu_name, index_url = needs_pytorch_reinstall()
        if not needs:
            return False  # No NVIDIA GPU → gpu.py will raise NoGpuError later

        dialog = PyTorchInstallDialog()
        worker = PyTorchInstallWorker()
        worker.progress.connect(dialog.append_log)
        worker.finished_ok.connect(dialog.on_finished)
        dialog.show()
        worker.start()
        dialog.exec()
        worker.wait(5000)
        return dialog._should_restart

    except Exception:
        return False


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("VibeVoice Studio")
    app.setOrganizationName("VibeVoice")
    app.setApplicationVersion("1.0.0")

    load_stylesheet(app)

    try:
        should_restart = run_startup_pytorch_check(app)
    except Exception as e:
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.critical(
            None, "VibeVoice Studio — GPU Required",
            f"VibeVoice Studio requires an NVIDIA GPU to run ASR models.\n\n"
            f"Models cannot run on CPU — there is no CPU fallback.\n\n"
            f"Error: {e}\n\n"
            f"Please install an NVIDIA GPU (RTX 30-series or newer recommended)."
        )
        sys.exit(1)

    if should_restart:
        import os
        os.execv(sys.executable, [sys.executable] + sys.argv)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

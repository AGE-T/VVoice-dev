"""The tests run without a GPU, models, a microphone or the user's own data."""
import os
import sys
import tempfile
from pathlib import Path

# Before any vibevoice import: the stores read these paths at import time.
os.environ["APPDATA"] = tempfile.mkdtemp(prefix="vibevoice_tests_")
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.pop("HF_TOKEN", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp):
    from vibevoice.ui.main_window import MainWindow
    w = MainWindow()
    yield w
    w._status_timer.stop()
    w._pages["live"]._is_recording = False
    w.deleteLater()

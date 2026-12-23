"""Is everything there that the application needs? Opened from Settings."""
from __future__ import annotations

import os
import platform
import time
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea, QWidget,
)

from ... import __version__
from ...native import runtime
from .base_page import BasePage

GREEN, AMBER = "#10B981", "#F59E0B"


def check_files() -> tuple[bool, str]:
    missing = runtime.missing_files()
    return (not missing, "Speech recognition, speaker recognition: in place" if not missing else
            "Missing, install the application again: " + ", ".join(missing))


def check_card() -> tuple[bool, str]:
    names = runtime.graphics_cards()
    if runtime.has_gpu():
        return True, ", ".join(names) or "Available"
    return False, "No graphics card with DirectX 12. The application works, but slowly."


def check_models() -> tuple[bool, str]:
    """Loads the smallest model that runs on the card, and computes with it."""
    if runtime.missing_files():
        return False, "The model files are missing."
    import numpy as np
    started = time.time()
    session = runtime.open_model("speakers/segmentation.onnx", b=1)
    shape = [d if isinstance(d, int) else 1 for d in session.get_inputs()[0].shape]
    session.run(None, {session.get_inputs()[0].name: np.zeros(shape, np.float32)})
    where = "graphics card" if runtime.device_of(session) == "dml" else "processor"
    return where != "processor" or not runtime.has_gpu(), f"Works on the {where} ({time.time() - started:.1f} s)"


def check_microphone() -> tuple[bool, str]:
    import sounddevice
    try:
        return True, sounddevice.query_devices(kind="input")["name"]
    except (sounddevice.PortAudioError, ValueError):
        return False, "No microphone found. Files still work; Live needs one."


def check_video() -> tuple[bool, str]:
    from PySide6.QtMultimedia import QAudioDecoder
    return QAudioDecoder().isSupported(), "MP4, MKV, MOV, M4A and others can be opened"


def check_folder() -> tuple[bool, str]:
    folder = Path(os.environ.get("APPDATA", Path.home())) / "VibeVoiceStudio"
    folder.mkdir(parents=True, exist_ok=True)
    probe = folder / ".write_test"
    probe.write_text("ok", encoding="utf-8")
    probe.unlink()
    return True, str(folder)


CHECKS: dict[str, Callable[[], tuple[bool, str]]] = {
    "Model files": check_files, "Graphics card": check_card, "Running the models": check_models,
    "Microphone": check_microphone, "Reading videos": check_video, "Saving transcripts": check_folder,
}


class _Checker(QThread):
    checked = Signal(str, bool, str)

    def run(self) -> None:
        for name, check in CHECKS.items():
            try:
                ok, text = check()
            except Exception as e:  # noqa: BLE001 - the reason is the result
                ok, text = False, str(e) or type(e).__name__
            self.checked.emit(name, ok, text)


class DiagnosticsPage(BasePage):
    def __init__(self, ctx) -> None:
        super().__init__(ctx, "Checking the computer", "")
        self._checker: Optional[_Checker] = None
        self._results: dict[str, tuple[bool, str]] = {}

        bar = QHBoxLayout()
        back = QPushButton("Back to Settings")
        back.clicked.connect(lambda: self.ctx.navigate("settings"))
        self._run_btn = QPushButton("Check again")
        self._run_btn.clicked.connect(self.run_checks)
        self._export_btn = QPushButton("Save report…")
        self._export_btn.setToolTip("A text file with every detail, for whoever helps you.")
        self._export_btn.clicked.connect(self._export_report)
        self._overall = QLabel()
        bar.addWidget(back)
        bar.addWidget(self._overall, 1)
        bar.addWidget(self._run_btn)
        bar.addWidget(self._export_btn)
        self.content_layout.addLayout(bar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        host = QWidget()
        grid = QGridLayout(host)
        grid.setContentsMargins(0, 0, 8, 0)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)
        grid.setColumnStretch(2, 1)
        self._rows: dict[str, tuple[QLabel, QLabel]] = {}
        for r, name in enumerate(CHECKS):
            mark, info = QLabel("…"), QLabel()
            mark.setFixedWidth(20)
            info.setWordWrap(True)
            info.setObjectName("caption")
            grid.addWidget(mark, r, 0, Qt.AlignTop)
            grid.addWidget(QLabel(name), r, 1, Qt.AlignTop)
            grid.addWidget(info, r, 2)
            self._rows[name] = (mark, info)
        grid.setRowStretch(len(CHECKS), 1)
        scroll.setWidget(host)
        self.content_layout.addWidget(scroll, 1)

    def run_checks(self) -> None:
        if self._checker is not None:
            return
        self._results = {}
        for mark, info in self._rows.values():
            mark.setText("…")
            mark.setStyleSheet("")
            info.clear()
        self._run_btn.setEnabled(False)
        self._export_btn.setEnabled(False)
        self._overall.setText("Checking…")
        self._checker = _Checker(self)
        self._checker.checked.connect(self._on_checked)
        self._checker.finished.connect(self._on_finished)
        self._checker.start()

    @Slot(str, bool, str)
    def _on_checked(self, name: str, ok: bool, text: str) -> None:
        self._results[name] = (ok, text)
        mark, info = self._rows[name]
        mark.setText("✓" if ok else "!")
        mark.setStyleSheet(f"color: {GREEN if ok else AMBER}; font-weight: 700;")
        info.setText(text)

    @Slot()
    def _on_finished(self) -> None:
        self._checker = None
        bad = sum(not ok for ok, _ in self._results.values())
        self._overall.setText("Everything is in order." if not bad else
                              f"{bad} thing(s) need attention, marked with “!”.")
        self._run_btn.setEnabled(True)
        self._export_btn.setEnabled(True)

    def _report(self) -> str:
        lines = [f"VibeVoice Studio {__version__}", time.strftime("%Y-%m-%d %H:%M:%S"),
                 platform.platform(), f"{platform.processor()}, {os.cpu_count()} threads",
                 f"Models: {runtime.models_folder()}", ""]
        return "\n".join(lines + [f"[{'OK' if ok else '!!'}] {name}: {text}"
                                  for name, (ok, text) in self._results.items()]) + "\n"

    def _export_report(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save report", f"vibevoice-diagnostics-{int(time.time())}.txt", "Text (*.txt)")
        if not path:
            return
        try:
            Path(path).write_text(self._report(), encoding="utf-8")
            self.log(f"Saved: {path}")
        except OSError as e:
            QMessageBox.critical(self, "Not saved", str(e))

    def refresh(self) -> None:
        if not self._results:
            self.run_checks()

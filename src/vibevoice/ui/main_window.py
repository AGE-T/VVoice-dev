"""
VibeVoice Studio — Main Window

Professional multi-page desktop application with a left sidebar navigation
and a QStackedWidget for page switching.
"""
from __future__ import annotations
from PySide6.QtWidgets import (
    QFrame, QMainWindow, QHBoxLayout, QStackedWidget, QStatusBar, QMessageBox, QVBoxLayout,
)

from .app_context import app_context
from .widgets.backdrop import Backdrop
from .widgets.sidebar import Sidebar
from .pages.transcription_page import TranscriptionPage
from .pages.live_page import LivePage
from .pages.history_page import HistoryPage
from .pages.settings_page import SettingsPage
from .pages.diagnostics_page import DiagnosticsPage


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VibeVoice Studio")
        self.setMinimumSize(980, 700)
        self.resize(1240, 820)

        central = Backdrop()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        self.sidebar = Sidebar()
        self.sidebar.page_requested.connect(self._navigate)
        layout.addWidget(self.sidebar)

        panel = QFrame()
        panel.setObjectName("panel")
        QVBoxLayout(panel).setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        panel.layout().addWidget(self.stack)
        layout.addWidget(panel, 1)

        self._pages = {
            "transcription": TranscriptionPage(app_context),
            "live": LivePage(app_context),
            "history": HistoryPage(app_context),
            "settings": SettingsPage(app_context),
            "diagnostics": DiagnosticsPage(app_context),   # opened from Settings
        }

        for page in self._pages.values():
            self.stack.addWidget(page)

        self.sidebar.add_keyboard_shortcuts(self)
        self.setStatusBar(QStatusBar())
        app_context.set_window(self._navigate, self._pages,
                               lambda text: self.statusBar().showMessage(text, 15000))
        self._navigate("transcription")

    def closeEvent(self, event) -> None:
        """Save a live recording and stop the workers before exiting."""
        live, files = self._pages["live"], self._pages["transcription"]
        if getattr(live, "_stopping", False):
            event.ignore()  # already saving; the user can close it afterwards
            return
        worker = files._pipeline_worker
        busy = worker is not None and worker.isRunning()
        if live._is_recording or busy:
            what = ("A live recording is running. Stop it, save it and exit?"
                    if live._is_recording else
                    "A transcription is running. Cancel it and exit?")
            if QMessageBox.question(self, "VibeVoice Studio", what) != QMessageBox.Yes:
                event.ignore()
                return
        live.shutdown()
        if busy:
            worker.cancel()
            worker.wait(30000)
        super().closeEvent(event)

    def _navigate(self, page_key: str) -> None:
        page = self._pages[page_key]
        self.stack.setCurrentWidget(page)
        self.sidebar.select_page("settings" if page_key == "diagnostics" else page_key)
        page.refresh()

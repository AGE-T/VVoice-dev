"""
VibeVoice Studio — Main Window

Professional multi-page desktop application with a left sidebar navigation
and a QStackedWidget for page switching.
"""
from __future__ import annotations
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QStackedWidget, QStatusBar, QLabel,
    QMessageBox,
)

from .app_context import app_context
from .widgets.sidebar import Sidebar
from .pages.home_page import HomePage
from .pages.transcription_page import TranscriptionPage
from .pages.live_page import LivePage
from .pages.models_page import ModelsPage
from .pages.downloads_page import DownloadsPage
from .pages.export_page import ExportPage
from .pages.history_page import HistoryPage
from .pages.settings_page import SettingsPage
from .pages.diagnostics_page import DiagnosticsPage
from .pages.about_page import AboutPage


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VibeVoice Studio — Speech Studio")
        self.setMinimumSize(1200, 780)
        self.resize(1400, 900)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.sidebar = Sidebar()
        self.sidebar.page_requested.connect(self._navigate)
        layout.addWidget(self.sidebar)

        sep = QWidget()
        sep.setFixedWidth(1)
        sep.setStyleSheet("background-color: #30363d;")
        layout.addWidget(sep)

        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)

        self._pages = {
            "home":          HomePage(ctx=app_context),
            "transcription": TranscriptionPage(ctx=app_context),
            "live":          LivePage(ctx=app_context),
            "models":        ModelsPage(ctx=app_context),
            "downloads":     DownloadsPage(ctx=app_context),
            "export":        ExportPage(ctx=app_context),
            "history":       HistoryPage(ctx=app_context),
            "settings":      SettingsPage(ctx=app_context),
            "diagnostics":   DiagnosticsPage(ctx=app_context),
            "about":         AboutPage(ctx=app_context),
        }

        self._page_index: dict[str, int] = {}
        for key, page in self._pages.items():
            idx = self.stack.addWidget(page)
            self._page_index[key] = idx

        app_context.set_navigation(self._navigate, self._pages)
        self.sidebar.add_keyboard_shortcuts(self)

        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._engine_status_label = QLabel("● No model loaded")
        self._engine_status_label.setStyleSheet("font-weight: bold; padding: 2px 8px; color: #6b7280;")
        self._status_label = QLabel("Ready")
        self._status_label.setStyleSheet("color: #6b7280; padding: 2px 8px;")
        self._status_bar.addWidget(self._status_label, 1)
        self._status_bar.addPermanentWidget(self._engine_status_label)

        app_context.add_log_callback(self._on_log)
        self._navigate("home")

        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._update_engine_status)
        self._status_timer.start(2000)
        self._update_engine_status()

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
        if page_key in self._page_index:
            self.stack.setCurrentIndex(self._page_index[page_key])
            self.sidebar.select_page(page_key)
            page = self._pages.get(page_key)
            if page:
                try:
                    page.refresh()
                except Exception:
                    pass

    def _on_log(self, message: str) -> None:
        self._status_label.setText(message)

    def _update_engine_status(self) -> None:
        try:
            mm = app_context.model_manager
            if mm.is_ready:
                self._engine_status_label.setText(f"● {mm.active_model.name} — Ready")
                self._engine_status_label.setStyleSheet("font-weight: bold; padding: 2px 8px; color: #10b981;")
            else:
                state = mm.active_state.value if mm.active_state else "unloaded"
                self._engine_status_label.setText(f"● {state}")
                self._engine_status_label.setStyleSheet("font-weight: bold; padding: 2px 8px; color: #6b7280;")
        except Exception:
            pass

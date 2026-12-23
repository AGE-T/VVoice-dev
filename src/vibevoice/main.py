"""Starts the application."""
import logging
import logging.handlers
import os
import sys
from pathlib import Path

from PySide6.QtCore import QDir
from PySide6.QtGui import QColor, QFont, QIcon, QPalette
from PySide6.QtWidgets import QApplication, QMessageBox

from vibevoice import __version__

LOG_FILE = Path(os.environ.get("APPDATA", Path.home())) / "VibeVoiceStudio" / "vibevoice.log"


def start_log() -> None:
    """The exe has no console: what happens goes to a small file. Never the texts."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(LOG_FILE, maxBytes=500_000, backupCount=1, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])


def report_crash(kind, error, trace) -> None:
    logging.getLogger("vibevoice").critical("Unexpected error", exc_info=(kind, error, trace))
    if QApplication.instance():
        QMessageBox.critical(None, "VibeVoice Studio", f"Something went wrong: {error}\n\nDetails: {LOG_FILE}")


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

    # A name for the folder: Qt cannot read a style that has "ű" in a path.
    ui = Path(__file__).parent / "ui"
    QDir.addSearchPath("icons", str(ui / "icons"))
    app.setStyleSheet((ui / "dark_theme.qss").read_text(encoding="utf-8"))


def main() -> int:
    if sys.platform == "win32":
        import ctypes                              # its own icon on the taskbar
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VibeVoice.Studio")
    app = QApplication(sys.argv)
    app.setApplicationName("VibeVoice Studio")
    app.setOrganizationName("VibeVoice")
    app.setApplicationVersion(__version__)
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "ui" / "app.ico")))
    try:
        start_log()
    except OSError:
        pass                                       # works without a log too
    sys.excepthook = report_crash
    load_stylesheet(app)

    from vibevoice.ui.main_window import MainWindow
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

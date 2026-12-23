"""Starts the application."""
import logging
import logging.handlers
import os
import sys
from pathlib import Path

from PySide6.QtCore import QByteArray, QDir
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPalette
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
    ui = Path(__file__).parent / "ui"
    for file in (ui / "fonts").glob("*.ttf"):
        # From memory: Qt does not have to open a path that has "ű" in it.
        QFontDatabase.addApplicationFontFromData(QByteArray(file.read_bytes()))
    app.setFont(QFont("Inter", 10))

    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#1A1A1A"))
    palette.setColor(QPalette.WindowText, QColor("#F5F5F5"))
    palette.setColor(QPalette.Base, QColor("#0F0F0F"))
    palette.setColor(QPalette.AlternateBase, QColor("#242424"))
    palette.setColor(QPalette.Text, QColor("#F5F5F5"))
    palette.setColor(QPalette.Button, QColor("#2E2E2E"))
    palette.setColor(QPalette.ButtonText, QColor("#F5F5F5"))
    palette.setColor(QPalette.Highlight, QColor("#6d3bd7"))
    palette.setColor(QPalette.HighlightedText, QColor("#FFFFFF"))
    app.setPalette(palette)

    # A name for the folder: Qt cannot read a style that has "ű" in a path.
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

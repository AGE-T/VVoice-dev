"""The speech model on this computer: is it there, and downloading it."""
from __future__ import annotations

import threading

from . import huggingface_downloader as hub

SIZE = 3_918_500_000
SIZE_TEXT = "3.9 GB"


def folder():
    from ..asr.engines.canary.engine import MODEL_ID
    return hub.get_model_path(MODEL_ID)


def is_installed() -> bool:
    return (folder() / "model.safetensors").is_file()


def percent() -> int:
    """How much of the model is here, unfinished files included."""
    size = 0
    for f in folder().rglob("*"):
        try:
            size += f.stat().st_size if f.is_file() else 0
        except OSError:
            pass  # renamed in the meantime
    return min(99, round(100 * size / SIZE))


class Download:
    """Downloads in the background. A daemon thread: it does not hold up
    closing the application, and an interrupted download continues later."""

    def __init__(self) -> None:
        self.error = ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        from ..asr.engines.canary.engine import MODEL_ID
        try:
            hub._download_sync(MODEL_ID)
        except Exception as e:  # noqa: BLE001
            self.error = str(e) or type(e).__name__

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

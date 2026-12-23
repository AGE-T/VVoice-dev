"""
VibeVoice Studio — Application Context

Shared singleton holding references to all major services and providing
navigation between pages.
"""
from __future__ import annotations
from typing import Callable, Optional


class AppContext:
    """Shared application context — the glue between pages."""

    def __init__(self) -> None:
        from ..asr.model_manager import model_manager
        from ..store.history import history_store
        from ..store.settings_store import settings_store
        self.model_manager = model_manager
        self.history_store = history_store
        self.settings = settings_store
        self._navigate_fn: Optional[Callable[[str], None]] = None
        self._pages: dict = {}
        self._log_callbacks: list[Callable[[str], None]] = []
        self._subscribers: dict[str, list[Callable]] = {}
        self.last_transcript: str = ""
        self.last_segments: list = []
        self.last_filename: str = ""

    def set_navigation(self, navigate_fn: Callable[[str], None], pages: dict) -> None:
        self._navigate_fn = navigate_fn
        self._pages = pages

    def navigate(self, page_key: str) -> None:
        if self._navigate_fn:
            self._navigate_fn(page_key)

    def get_page(self, page_key: str):
        return self._pages.get(page_key)

    def log(self, message: str) -> None:
        for cb in self._log_callbacks:
            try:
                cb(message)
            except Exception:
                pass

    def add_log_callback(self, cb: Callable[[str], None]) -> None:
        self._log_callbacks.append(cb)

    def subscribe(self, event: str, cb: Callable) -> None:
        self._subscribers.setdefault(event, []).append(cb)

    def emit(self, event: str, *args, **kwargs) -> None:
        for cb in self._subscribers.get(event, []):
            try:
                cb(*args, **kwargs)
            except Exception:
                pass

    def set_last_transcript(self, text: str, segments: list, filename: str) -> None:
        self.last_transcript = text
        self.last_segments = segments
        self.last_filename = filename
        self.emit("transcript_available")


app_context = AppContext()

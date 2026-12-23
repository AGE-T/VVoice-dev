"""What the pages share: settings, history, navigation, messages."""
from __future__ import annotations
from typing import Callable, Optional


class AppContext:
    def __init__(self) -> None:
        from ..store.history import history_store
        from ..store.settings_store import settings_store
        self.history_store = history_store
        self.settings = settings_store
        self._navigate_fn: Optional[Callable[[str], None]] = None
        self._pages: dict = {}
        self._show_message: Callable[[str], None] = lambda message: None

    def set_window(self, navigate: Callable[[str], None], pages: dict,
                   show_message: Callable[[str], None]) -> None:
        self._navigate_fn = navigate
        self._pages = pages
        self._show_message = show_message

    def navigate(self, page_key: str) -> None:
        if self._navigate_fn:
            self._navigate_fn(page_key)

    def get_page(self, page_key: str):
        return self._pages.get(page_key)

    def log(self, message: str) -> None:
        """Show a short message to the user at the bottom of the window."""
        self._show_message(message)


app_context = AppContext()

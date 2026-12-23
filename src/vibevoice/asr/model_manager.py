"""
VibeVoice Studio — Model Manager (Python)

The GUI-facing facade that manages the ASR adapter lifecycle. The GUI talks
ONLY to the Model Manager — never to individual adapters. This is the single
chokepoint responsible for:

  - selecting the active model
  - downloading / loading / unloading
  - switching between models
  - caching loaded adapters
  - reporting load progress to the UI

Design principle: adding a new model requires only a registry entry + an
adapter. The Model Manager and GUI do not change.

Mirrors the TypeScript `model-manager.ts`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Optional

from .types import AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta
from .adapter_factory import get_adapter, release_adapter
from .models import DEFAULT_MODEL_ID, get_all_models, get_available_models, get_model_meta

# Persisted settings location.
_CONFIG_DIR = Path(os.environ.get("APPDATA", Path.home())) / "VibeVoiceStudio"
_CONFIG_FILE = _CONFIG_DIR / "settings.json"


def _load_active_model_id() -> str:
    """Load the persisted model id (falls back to the default)."""
    try:
        if _CONFIG_FILE.exists():
            data = json.loads(_CONFIG_FILE.read_text(encoding="utf-8"))
            mid = data.get("activeModelId", DEFAULT_MODEL_ID)
            if get_model_meta(mid):
                return mid
    except Exception:
        pass
    # Prefer the default if available, else the first available model.
    default = get_model_meta(DEFAULT_MODEL_ID)
    if default and default.available:
        return default.id
    avail = get_available_models()
    return avail[0].id if avail else DEFAULT_MODEL_ID


def _save_active_model_id(model_id: str) -> None:
    """Persist the user's model choice."""
    try:
        _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        data = {}
        if _CONFIG_FILE.exists():
            data = json.loads(_CONFIG_FILE.read_text(encoding="utf-8"))
        data["activeModelId"] = model_id
        _CONFIG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass  # best-effort persistence


class ModelManager:
    """
    The Model Manager. A single shared instance drives the whole app.
    """

    def __init__(self) -> None:
        self._active_id: str = _load_active_model_id()
        self._listeners: list[Callable[[], None]] = []

    @property
    def active_model(self) -> AsrModelMeta:
        """The currently selected model's metadata."""
        return get_model_meta(self._active_id) or get_all_models()[0]

    @property
    def active_adapter(self) -> AsrAdapter:
        """The adapter for the active model (cached)."""
        return get_adapter(self.active_model)

    @property
    def active_state(self) -> AsrAdapterState:
        """Current lifecycle state of the active adapter."""
        return self.active_adapter.get_state()

    @property
    def is_ready(self) -> bool:
        """Whether the active adapter is ready for inference."""
        return self.active_state == AsrAdapterState.READY

    def subscribe(self, fn: Callable[[], None]) -> Callable[[], None]:
        """Subscribe to manager state changes."""
        self._listeners.append(fn)

        def _unsub() -> None:
            try:
                self._listeners.remove(fn)
            except ValueError:
                pass

        return _unsub

    def _notify(self) -> None:
        for fn in self._listeners:
            try:
                fn()
            except Exception:
                pass

    def list_models(self) -> list[AsrModelMeta]:
        """All registered models (for the picker UI)."""
        return get_all_models()

    async def select_model(self, model_id: str) -> None:
        """Switch to a different model. Unloads the previous adapter first."""
        if model_id == self._active_id:
            return
        meta = get_model_meta(model_id)
        if meta is None:
            raise ValueError(f"Unknown model: {model_id}")
        # Unload the current adapter (frees VRAM) before switching.
        await self.active_adapter.unload()
        self._active_id = model_id
        _save_active_model_id(model_id)
        self._notify()

    async def load_active(
        self, on_progress: Optional[Callable[[AsrLoadStage], None]] = None
    ) -> None:
        """Download + load the active model. Idempotent."""
        await self.active_adapter.load(on_progress)
        self._notify()

    async def unload_active(self) -> None:
        """Unload the active model."""
        await self.active_adapter.unload()
        self._notify()


# The single shared Model Manager instance for the whole application.
model_manager = ModelManager()

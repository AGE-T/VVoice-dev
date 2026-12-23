"""
VibeVoice Studio — Application Settings Store
"""
from __future__ import annotations
import logging, os
from pathlib import Path
from typing import Any

from .json_file import load_json, save_json

logger = logging.getLogger(__name__)

_CONFIG_DIR = Path(os.environ.get("APPDATA", Path.home())) / "VibeVoiceStudio"
_SETTINGS_FILE = _CONFIG_DIR / "app_settings.json"

_DEFAULTS: dict[str, Any] = {
    "settings_version": 4,
    # Files
    "default_language": "auto",
    "default_task": "transcribe",
    # Live
    "live_microphone": "",
    "live_language": "auto",
    "live_silence_threshold": 0.02,
    "live_pause_duration_ms": 700,
    "live_save_audio": True,
    "live_audio_save_location": "",
    # Saving a transcript
    "export_format": "docx",
    "export_speakers": True,
    "export_times": True,
}


def _languages() -> tuple[str, ...]:
    from ..asr.engines.canary.engine import LANGUAGES
    return LANGUAGES


class SettingsStore:
    def __init__(self) -> None:
        self._data: dict[str, Any] = dict(_DEFAULTS)
        self._load()

    def _load(self) -> None:
        saved = load_json(_SETTINGS_FILE, {})
        # Version 4: only the options that do something are left.
        if saved.get("settings_version", 1) < 4:
            self._keep_token(saved.get("hf_token", ""))
            saved = {k: v for k, v in saved.items() if k in _DEFAULTS}
            if saved.get("default_language", "auto") not in ("auto", *_languages()):
                saved["default_language"] = "auto"
            saved["settings_version"] = 4
        self._data.update(saved)

    @staticmethod
    def _keep_token(token: str) -> None:
        """The Hugging Face token has its own file."""
        from ..downloaders import huggingface_downloader as hub
        if token and not hub._TOKEN_FILE.exists():
            hub.save_hf_token(token)

    def _save(self) -> None:
        try:
            save_json(_SETTINGS_FILE, self._data)
        except OSError:
            logger.exception("Could not save the settings")

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default if default is not None else _DEFAULTS.get(key))

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        self._save()

    def get_all(self) -> dict[str, Any]:
        return dict(self._data)

    def reset_to_defaults(self) -> None:
        self._data = dict(_DEFAULTS)
        self._save()


settings_store = SettingsStore()

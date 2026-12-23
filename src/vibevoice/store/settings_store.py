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
    "settings_version": 3,
    "theme": "dark", "ui_language": "en",
    "download_location": "", "model_cache_location": "",
    "default_model_id": "", "default_language": "auto",
    "gpu_preference": "auto", "cpu_fallback": False,
    "ffmpeg_location": "", "auto_updates": False, "telemetry": False,
    "default_task": "transcribe",
    "default_export_format": "txt", "export_location": "",
    # Live recording settings
    "live_save_audio": True,
    "live_audio_save_location": "",
    "live_show_waveform": True,
    "live_waveform_color": "#10b981",
}

# Options that only the earlier Whisper engines had.
_WHISPER_ONLY = (
    "asr_engine_id", "crisperwhisper_model_size", "default_beam_size", "default_temperature",
    "default_chunk_length_s", "default_batch_size", "default_word_timestamps",
    "default_condition_on_prev_tokens", "default_compression_ratio_threshold",
    "default_no_speech_threshold", "default_logprob_threshold", "default_max_new_tokens",
)


def _languages() -> tuple[str, ...]:
    from ..asr.engines.canary.engine import LANGUAGES
    return LANGUAGES


class SettingsStore:
    def __init__(self) -> None:
        self._data: dict[str, Any] = dict(_DEFAULTS)
        self._load()

    def _load(self) -> None:
        saved = load_json(_SETTINGS_FILE, {})
        # Version 3: Canary replaced the Whisper engines.
        if saved.get("settings_version", 1) < 3:
            for key in _WHISPER_ONLY:
                saved.pop(key, None)
            saved["default_model_id"] = ""
            if saved.get("default_language", "auto") not in ("auto", *_languages()):
                saved["default_language"] = "auto"
            saved["settings_version"] = 3
        self._data.update(saved)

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

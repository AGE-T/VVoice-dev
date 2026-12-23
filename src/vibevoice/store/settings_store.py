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
    "settings_version": 2,
    "theme": "dark", "ui_language": "en",
    "download_location": "", "model_cache_location": "",
    "default_model_id": "", "default_language": "auto",
    "gpu_preference": "auto", "cpu_fallback": False,
    "ffmpeg_location": "", "auto_updates": False, "telemetry": False,
    "default_task": "transcribe", "default_beam_size": 1,
    "default_temperature": "0.0,0.2,0.4,0.6,0.8,1.0",
    "default_chunk_length_s": 30, "default_batch_size": 1,
    "default_word_timestamps": False, "default_condition_on_prev_tokens": True,
    "default_compression_ratio_threshold": 2.4,
    "default_no_speech_threshold": 0.6, "default_logprob_threshold": -1.0,
    # 224 — the safe max. Whisper's hard limit is 448 total (prompt + generated).
    # The prompt typically uses 30-150 tokens, so 224 leaves enough room.
    # The old default (448) caused frequent token-limit crashes.
    "default_max_new_tokens": 224,
    "default_export_format": "txt", "export_location": "",
    # Live recording settings
    "live_save_audio": True,
    "live_audio_save_location": "",
    "live_show_waveform": True,
    "live_waveform_color": "#10b981",
    # CrisperWhisper settings
    "crisperwhisper_model_size": "large",
}


class SettingsStore:
    def __init__(self) -> None:
        self._data: dict[str, Any] = dict(_DEFAULTS)
        self._load()

    def _load(self) -> None:
        saved = load_json(_SETTINGS_FILE, {})
        # Before version 2 this switch had no effect: the context was always on.
        # A saved "off" was the default, not a choice that anyone saw working.
        if saved.get("settings_version", 1) < 2:
            saved["default_condition_on_prev_tokens"] = True
            saved["settings_version"] = 2
        self._data.update(saved)
        # 1.35 was the old default. Normal speech exceeds it, so Whisper redid
        # about half of the segments with random sampling.
        if self._data.get("default_compression_ratio_threshold") == 1.35:
            self._data["default_compression_ratio_threshold"] = 2.4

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

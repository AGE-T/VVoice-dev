"""
VibeVoice Studio — Transcription History Store
"""
from __future__ import annotations
import logging, os, time, uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from .json_file import load_json, save_json

logger = logging.getLogger(__name__)

_CONFIG_DIR = Path(os.environ.get("APPDATA", Path.home())) / "VibeVoiceStudio"
_HISTORY_FILE = _CONFIG_DIR / "history.json"
_MAX_HISTORY_ENTRIES = 500


@dataclass
class HistoryEntry:
    id: str
    timestamp: float
    filename: str
    file_path: str
    model_id: str
    model_name: str
    language: str
    task: str
    text: str
    segments: list = field(default_factory=list)
    duration_seconds: float = 0.0
    processing_seconds: float = 0.0
    chars: int = 0
    engine: str = ""
    # Waveform data (V2.3): serialized WaveformModel for replay/review.
    # None for offline transcriptions (no waveform recorded); populated for
    # Live sessions. Contains: {"peak_buffer": {...}, "markers": [...], "is_final": True}
    waveform_data: Optional[dict] = None
    # The names that the user gave: {"Speaker 1": "Anna"}
    speaker_names: dict = field(default_factory=dict)

    @property
    def date_str(self) -> str:
        import datetime
        return datetime.datetime.fromtimestamp(self.timestamp).strftime("%Y-%m-%d %H:%M")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "HistoryEntry":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class HistoryStore:
    def __init__(self) -> None:
        self._entries: list[HistoryEntry] = []
        self._load()

    def _load(self) -> None:
        data = load_json(_HISTORY_FILE, [])
        self._entries = [HistoryEntry.from_dict(e) for e in data]

    def save(self) -> None:
        try:
            save_json(_HISTORY_FILE, [e.to_dict() for e in self._entries], indent=None)
        except OSError:
            logger.exception("Could not save the history")

    def add(self, entry: HistoryEntry) -> None:
        if not entry.id:
            entry.id = str(uuid.uuid4())
        if not entry.timestamp:
            entry.timestamp = time.time()
        self._entries.insert(0, entry)
        if len(self._entries) > _MAX_HISTORY_ENTRIES:
            self._entries = self._entries[:_MAX_HISTORY_ENTRIES]
        self.save()

    def get(self, entry_id: str) -> Optional[HistoryEntry]:
        for e in self._entries:
            if e.id == entry_id:
                return e
        return None

    def get_all(self) -> list[HistoryEntry]:
        return list(self._entries)

    def search(self, query: str) -> list[HistoryEntry]:
        q = query.lower()
        return [e for e in self._entries if q in e.filename.lower() or q in e.text.lower() or
                any(q in n.lower() for n in (e.speaker_names or {}).values())]

    def delete(self, entry_id: str) -> None:
        self._entries = [e for e in self._entries if e.id != entry_id]
        self.save()

    def clear(self) -> None:
        self._entries = []
        self.save()


history_store = HistoryStore()

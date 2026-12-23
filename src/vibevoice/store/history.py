"""
VibeVoice Studio — Transcription History Store
"""
from __future__ import annotations
import json, os, time, uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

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
        try:
            if _HISTORY_FILE.exists():
                data = json.loads(_HISTORY_FILE.read_text(encoding="utf-8"))
                self._entries = [HistoryEntry.from_dict(e) for e in data]
        except Exception:
            self._entries = []

    def _save(self) -> None:
        try:
            _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            data = [e.to_dict() for e in self._entries]
            _HISTORY_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def add(self, entry: HistoryEntry) -> None:
        if not entry.id:
            entry.id = str(uuid.uuid4())
        if not entry.timestamp:
            entry.timestamp = time.time()
        self._entries.insert(0, entry)
        if len(self._entries) > _MAX_HISTORY_ENTRIES:
            self._entries = self._entries[:_MAX_HISTORY_ENTRIES]
        self._save()

    def get(self, entry_id: str) -> Optional[HistoryEntry]:
        for e in self._entries:
            if e.id == entry_id:
                return e
        return None

    def get_all(self) -> list[HistoryEntry]:
        return list(self._entries)

    def search(self, query: str) -> list[HistoryEntry]:
        q = query.lower()
        return [e for e in self._entries if q in e.filename.lower() or q in e.text.lower() or q in e.model_name.lower()]

    def delete(self, entry_id: str) -> None:
        self._entries = [e for e in self._entries if e.id != entry_id]
        self._save()

    def clear(self) -> None:
        self._entries = []
        self._save()

    def duplicate(self, entry_id: str) -> Optional[HistoryEntry]:
        original = self.get(entry_id)
        if not original:
            return None
        new_entry = HistoryEntry(**{k: v for k, v in original.to_dict().items()})
        new_entry.id = str(uuid.uuid4())
        new_entry.timestamp = time.time()
        self.add(new_entry)
        return new_entry


history_store = HistoryStore()

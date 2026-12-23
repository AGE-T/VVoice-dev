"""
VibeVoice Studio — Adapter Factory (Python)

Maps a model id to a concrete `AsrAdapter` instance. This is the ONLY place
that knows about concrete adapter classes — everything else talks to the
`AsrAdapter` interface. Adding a new adapter = adding one branch here + a
registry entry.

Mirrors the TypeScript `adapter-factory.ts`.
"""

from __future__ import annotations

from .types import AsrAdapter, AsrModelMeta
from .adapters.whisper_adapter import WhisperAdapter

# Cache of adapter instances keyed by model id (one per model).
_cache: dict[str, AsrAdapter] = {}


def get_adapter(meta: AsrModelMeta) -> AsrAdapter:
    """Return the adapter for a model. Instances are cached."""
    if meta.id in _cache:
        return _cache[meta.id]
    adapter = _create_adapter(meta)
    _cache[meta.id] = adapter
    return adapter


def release_adapter(model_id: str) -> None:
    """Release a cached adapter (used when switching away from a model)."""
    _cache.pop(model_id, None)


def _create_adapter(meta: AsrModelMeta) -> AsrAdapter:
    """Instantiate the concrete adapter for a model's engine family."""
    engine_map = {"whisper": WhisperAdapter}
    cls = engine_map.get(meta.engine.value)
    if cls is None:
        raise ValueError(f"Unknown engine '{meta.engine}' for model {meta.id}")
    return cls(meta)

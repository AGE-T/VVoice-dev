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
from .adapters.vibevoice_adapter import VibeVoiceAdapter
from .adapters.whisper_adapter import WhisperAdapter
from .adapters.parakeet_adapter import ParakeetAdapter
from .adapters.canary_adapter import CanaryAdapter
from .adapters.moonshine_adapter import MoonshineAdapter
from .adapters.owsm_adapter import OWSMAdapter
from .adapters.cloud_adapter import ZaiCloudAdapter
from .adapters.ark_asr_adapter import ArkAsrAdapter
from .adapters.qwen3_asr_adapter import Qwen3AsrAdapter
from .adapters.fun_asr_adapter import FunAsrAdapter

# NOTE: MossAdapter was DELETED in V2.1 (RemoveMOSS-Complete) along with the
# MOSS engine. The only actively used adapter now is WhisperAdapter — the
# others are kept here as deprecated stubs in case future code paths still
# pass their engine id, but no model is registered for them in `models.py`.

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
    engine_map = {
        "vibevoice": VibeVoiceAdapter,
        "whisper": WhisperAdapter,
        "parakeet": ParakeetAdapter,
        "canary": CanaryAdapter,
        "moonshine": MoonshineAdapter,
        "owsm": OWSMAdapter,
        "zai-cloud": ZaiCloudAdapter,
        "ark-asr": ArkAsrAdapter,
        "qwen3-asr": Qwen3AsrAdapter,
        "fun-asr": FunAsrAdapter,
        # "moss" was removed in V2.1 (RemoveMOSS-Complete).
    }
    cls = engine_map.get(meta.engine.value)
    if cls is None:
        raise ValueError(f"Unknown engine '{meta.engine}' for model {meta.id}")
    return cls(meta)

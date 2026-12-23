"""VibeVoice Studio — ASR Engine Registry

A plugin-style registry for ASR engines. Engines register themselves at import
time. The EnginePool and UI query the registry to discover available engines,
their capabilities, and how to construct them.

Adding a new ASR engine:
    1. Create a module under asr/engines/<name>/
    2. Implement the AsrEngine interface (see pipeline/engines.py)
    3. Register via AsrEngineRegistry.register(...) — typically called from the
       engine package's ``__init__.py`` so registration happens automatically
       when the package is imported by ``asr/engines/__init__.py``

No other code changes needed. The EnginePool, UI, and pipeline all work with
the new engine automatically (UI shows/hides options based on the declared
EngineCapabilities, NOT based on engine names).

V2.2 (ModularASR-Registry-Capabilities): introduced to support CrisperWhisper
as a first-class ASR backend alongside faster-whisper. The EnginePool no
longer hardcodes FasterWhisperAsrEngine — it calls AsrEngineRegistry.create(
engine_id) instead. The first registered engine is "faster_whisper"; the
CrisperWhisper engine will be added in a follow-up task.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Optional

from ..pipeline.types import EngineCapabilities, EngineInfo

logger = logging.getLogger(__name__)


@dataclass
class AsrEngineFactory:
    """Factory + metadata for a registered ASR engine."""
    engine_id: str                          # "faster_whisper", "crisper_whisper"
    display_name: str                       # "Faster-Whisper (CT2)"
    factory: Callable[..., object]          # constructor: create(**kwargs) -> AsrEngine
    capabilities: EngineCapabilities
    description: str = ""                   # short human-readable summary
    default_model_id: str = ""              # the model to use by default


class AsrEngineRegistry:
    """Registry of available ASR engines.

    Engines register themselves at module import time. The registry is a
    singleton (class-level dict). Thread-safe for reads (registration happens
    at import, before any threads start).
    """
    # Class-level dict — shared across all instances (singleton pattern).
    # Maps engine_id → AsrEngineFactory.
    _engines: dict[str, AsrEngineFactory] = {}

    @classmethod
    def register(cls, factory: AsrEngineFactory) -> None:
        """Register an ASR engine. Called at import time by each engine module.

        If an engine_id is already registered, the new factory replaces the
        old one (useful for hot-reload during development; in production each
        engine_id is registered exactly once).
        """
        already = cls._engines.get(factory.engine_id)
        if already is not None:
            logger.info(
                "ASR engine re-registered (replacing existing): %s (%s)",
                factory.engine_id, factory.display_name,
            )
        cls._engines[factory.engine_id] = factory
        logger.info(
            "ASR engine registered: %s (%s)",
            factory.engine_id, factory.display_name,
        )

    @classmethod
    def create(cls, engine_id: str, **kwargs) -> object:
        """Construct an ASR engine instance by ID.

        Args:
            engine_id: which engine to construct (e.g. "faster_whisper")
            **kwargs: passed through to the engine's constructor

        Returns: a fresh AsrEngine instance (NOT loaded — caller must call
            .initialize() and .load() before use).

        Raises ValueError if the engine_id is unknown.
        """
        factory = cls._engines.get(engine_id)
        if factory is None:
            available = list(cls._engines.keys())
            raise ValueError(
                f"Unknown ASR engine: {engine_id!r}. "
                f"Available: {available}"
            )
        return factory.factory(**kwargs)

    @classmethod
    def get_capabilities(cls, engine_id: str) -> EngineCapabilities:
        """Get the declared capabilities for an engine.

        Returns an empty EngineCapabilities (all-False, supports_live=True) for
        unknown engine_ids — this lets the UI render safely even if a stale
        engine_id is passed (e.g. an engine that was uninstalled).
        """
        factory = cls._engines.get(engine_id)
        if factory is None:
            return EngineCapabilities()  # empty caps for unknown engine
        return factory.capabilities

    @classmethod
    def get_factory(cls, engine_id: str) -> Optional[AsrEngineFactory]:
        """Get the full factory entry for an engine, or None if unregistered."""
        return cls._engines.get(engine_id)

    @classmethod
    def list_engines(cls) -> list[str]:
        """List all registered engine IDs (insertion order, Python 3.7+)."""
        return list(cls._engines.keys())

    @classmethod
    def list_factories(cls) -> list[AsrEngineFactory]:
        """List all registered engine factories (for UI display).

        Returned in registration order. Each factory exposes display_name,
        engine_id, capabilities, and description — enough to populate a
        capability-driven engine selector without instantiating any engine.
        """
        return list(cls._engines.values())

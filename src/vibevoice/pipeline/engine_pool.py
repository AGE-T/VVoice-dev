"""Loads each engine once and keeps it for the next runs.
"""
from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

from .adapters.silero_vad_engine import SileroVadEngine
from .adapters.pyannote_speaker_engine import PyannoteSpeakerEngine
from .adapters.passthrough_vad_engine import PassthroughVadEngine
from .adapters.passthrough_alignment_engine import PassthroughAlignmentEngine
from .adapters.passthrough_speaker_engine import PassthroughSpeakerEngine

logger = logging.getLogger(__name__)

# Type alias for the status callback (emits a status message to the UI)
StatusCallback = Callable[[str], None]


class EnginePool:
    """Thread-safe singleton cache of loaded pipeline engines.

    Engines are loaded once and reused across pipeline runs. This saves
    3-5 seconds of model loading on every run after the first.

    The pool is keyed by (mode, engine_type). "whisper_diarization" is the only
    mode; the name is kept because it is stored in settings and history.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._engines: dict[str, object] = {}
        # Track which engines fell back to pass-through (with error details)
        # so the UI warning dialog can still show the real cause.
        self._fallback_errors: dict[str, tuple[str, str]] = {}

    def _key(self, mode: str, engine_type: str) -> str:
        """Build a cache key. There is one speech engine for every mode."""
        if engine_type == "asr":
            return "canary_asr"
        return f"{mode}_{engine_type}"

    def _get_or_load(
        self,
        key: str,
        engine_factory: Callable[[], object],
        load_fn: Callable[[object], None],
        status_cb: Optional[StatusCallback],
        engine_type: str,
        fallback_factory: Optional[Callable[[], object]] = None,
        fallback_name: str = "pass-through",
    ) -> tuple[object, str]:
        """Get a cached engine or load a new one.

        Returns (engine, impl_name) where impl_name is "silero" /
        "canary" / "pass-through" / etc. If the real engine fails to
        load and a fallback is provided, the fallback is cached and returned
        instead.

        The engine is only loaded ONCE. Subsequent calls return the cached
        instance immediately (after an is_ready() check).
        """
        with self._lock:
            cached = self._engines.get(key)
            if cached is not None:
                # Verify the cached engine is still ready
                if hasattr(cached, "is_ready") and cached.is_ready():
                    logger.info("EnginePool: reusing cached %s", engine_type)
                    # Determine impl_name from the cached engine type
                    impl = self._impl_name(cached, engine_type, fallback_name)
                    return cached, impl
                else:
                    # Engine was unloaded (e.g. GPU error) - reload it
                    logger.info("EnginePool: cached %s not ready, reloading", engine_type)
                    del self._engines[key]

            # Load the real engine
            try:
                engine = engine_factory()
                if hasattr(engine, "initialize"):
                    engine.initialize()
                if status_cb:
                    status_cb(f"Loading {engine_type}...")
                load_fn(engine)
                if status_cb:
                    status_cb(f"OK: {engine_type} loaded.")
                self._engines[key] = engine
                self._fallback_errors.pop(key, None)
                logger.info("EnginePool: loaded %s (%s)", engine_type, key)
                return engine, self._impl_name(engine, engine_type, fallback_name)
            except Exception as e:
                logger.exception("EnginePool: %s load failed", engine_type)
                if status_cb:
                    status_cb(f"WARNING: {engine_type} failed ({e}), using {fallback_name}.")
                # Store the error for the UI warning dialog
                import traceback
                self._fallback_errors[key] = (str(e), traceback.format_exc())
                # Fall back to pass-through if available
                if fallback_factory is not None:
                    # Not cached: the next run tries the real engine again
                    # (e.g. after a token was entered) and reports a failure.
                    fb = fallback_factory()
                    if hasattr(fb, "initialize"):
                        fb.initialize()
                    return fb, fallback_name
                raise

    @staticmethod
    def _impl_name(engine: object, engine_type: str, fallback_name: str) -> str:
        """Determine the implementation name from the engine type.

        """
        if fallback_name != "pass-through":
            # Already fell back
            return fallback_name
        # Map engine class to impl name (for engines still imported directly).
        if isinstance(engine, SileroVadEngine):
            return "silero"
        if isinstance(engine, PyannoteSpeakerEngine):
            return "pyannote"
        engine_id = getattr(engine, "__engine_id__", None)
        if engine_id:
            return engine_id
        # Final fallback: derive a name from the class. This path is reached
        # for unknown engines (e.g. a future registry-backed engine that
        # hasn't set __engine_id__ yet).
        cls_name = type(engine).__name__
        cleaned = (
            cls_name.lower()
            .replace("engine", "")
            .replace("asr", "")
            .strip()
        )
        return cleaned or fallback_name

    def get_vad(self, mode: str, status_cb: Optional[StatusCallback] = None):
        """Get the VAD engine (always Silero with pass-through fallback)."""
        key = self._key(mode, "vad")
        engine, impl = self._get_or_load(
            key,
            engine_factory=SileroVadEngine,
            load_fn=lambda e: e.load(),
            status_cb=status_cb,
            engine_type="Silero VAD",
            fallback_factory=PassthroughVadEngine,
            fallback_name="pass-through",
        )
        return engine, impl

    def get_asr(
        self,
        mode: str = "whisper_diarization",
        status_cb: Optional[StatusCallback] = None,
    ):
        """Get the speech engine. There is no substitute: a failure raises."""
        def factory():
            from ..asr.registry import AsrEngineRegistry
            return AsrEngineRegistry.create("canary")

        return self._get_or_load(
            self._key(mode, "asr"),
            engine_factory=factory,
            load_fn=lambda e: e.load(),
            status_cb=status_cb,
            engine_type="Canary speech model",
            fallback_name="canary",
        )

    def unload_asr(self) -> None:
        """Free the graphics memory of the speech model."""
        with self._lock:
            engine = self._engines.pop(self._key("", "asr"), None)
        if engine is not None:
            engine.unload()

    def get_alignment(self, mode: str, status_cb: Optional[StatusCallback] = None):
        """Get the alignment engine.

        Always pass-through: the speech engine gives the word times itself.
        """
        pt = PassthroughAlignmentEngine()
        pt.initialize()
        return pt, "pass-through"

    def get_speaker(self, mode: str, status_cb: Optional[StatusCallback] = None):
        """Get the speaker engine.

        Pass-through for any other mode.
        """
        if mode != "whisper_diarization":
            pt = PassthroughSpeakerEngine()
            pt.initialize()
            return pt, "pass-through"

        key = self._key(mode, "speaker")
        engine, impl = self._get_or_load(
            key,
            engine_factory=PyannoteSpeakerEngine,
            load_fn=lambda e: e.load(),
            status_cb=status_cb,
            engine_type="Pyannote diarization",
            fallback_factory=PassthroughSpeakerEngine,
            fallback_name="pass-through",
        )
        return engine, impl

    def get_fallback_error(self, mode: str, engine_type: str) -> Optional[tuple[str, str]]:
        """Get the (error_message, traceback) for a fallen-back engine.

        Returns None if the engine loaded successfully or if there's no
        fallback for this engine type. Used by the UI to show the real
        error in the diarization warning dialog.
        """
        key = self._key(mode, engine_type)
        return self._fallback_errors.get(key)

    def is_cached(self, mode: str, engine_type: str) -> bool:
        """Check if an engine is already cached and ready.

        Note: alignment is ALWAYS pass-through (stateless), so it's never
        cached. We return False for it so the worker's "N/4 engines cached"
        message doesn't claim alignment is cached when it isn't.
        """
        if engine_type == "alignment":
            # Pass-through — never cached but always "ready".
            return True
        key = self._key(mode, engine_type)
        with self._lock:
            cached = self._engines.get(key)
            if cached is None:
                return False
            if hasattr(cached, "is_ready"):
                return cached.is_ready()
            return True

    def unload_all(self) -> None:
        """Unload ALL cached engines to free GPU memory.

        Called when the user clicks "Clear Cache" or wants to free VRAM.
        After this, the next pipeline run will reload engines from scratch.
        """
        with self._lock:
            for key, engine in list(self._engines.items()):
                try:
                    if hasattr(engine, "unload"):
                        engine.unload()
                        logger.info("EnginePool: unloaded %s", key)
                except Exception as e:
                    logger.warning("EnginePool: failed to unload %s: %s", key, e)
            self._engines.clear()
            self._fallback_errors.clear()

    def get_cache_status(self) -> dict[str, str]:
        """Get a snapshot of which engines are cached and ready.

        Returns a dict like {"canary_asr": "ready",
        "whisper_diarization_speaker": "fallback"}.
        Used by the Models page to show live pipeline status.
        """
        with self._lock:
            result = {}
            for key, engine in self._engines.items():
                if hasattr(engine, "is_ready") and engine.is_ready():
                    result[key] = "ready"
                else:
                    result[key] = "not-ready"
            return result


# Singleton instance - one per process, shared by all consumers
engine_pool = EnginePool()

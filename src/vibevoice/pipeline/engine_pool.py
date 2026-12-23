"""VibeVoice Studio - Engine Pool (M1+M3, V2.1 single-mode, V2.2 registry)

Caches loaded pipeline engines so they are loaded ONCE and reused across
pipeline runs. Without this, every "Start Transcription" click reloads all
engines from scratch - wasting 3-5 seconds on model loading every time.

M3 changes (still in effect):
- WhisperAsrEngine replaced with FasterWhisperAsrEngine (CTranslate2 INT8).
- Wav2Vec2AlignmentEngine REMOVED — get_alignment() always returns
  PassthroughAlignmentEngine (faster-whisper provides word_timestamps natively).

V2.1 changes (RemoveMOSS-Complete):
- MossAsrEngine DELETED — the only ASR engine is FasterWhisperAsrEngine.
- The ``moss_e2e`` and ``whisper_only`` mode keys are kept as deprecated
  backwards-compat aliases so any code path that still passes them (e.g. an
  old saved ``transcription_mode`` value restored from settings) gets the
  same Faster-Whisper engine as ``whisper_diarization``.

V2.2 changes (ModularASR-Registry-Capabilities):
- ASR engine construction is now driven by ``AsrEngineRegistry`` instead of
  a hardcoded ``FasterWhisperAsrEngine`` reference. ``get_asr()`` takes an
  ``engine_id`` parameter (default ``"faster_whisper"``) and calls
  ``AsrEngineRegistry.create(engine_id)``. The registry is populated at
  import time by ``asr/engines/<name>/__init__.py`` modules.
- The ``FasterWhisperAsrEngine`` import was REMOVED — the class is now
  constructed indirectly through the registry. The legacy import path
  ``pipeline/adapters/faster_whisper_asr_engine.py`` is kept as a thin
  re-export shim for any external code that still imports it directly.
- Cache key for ASR now includes ``engine_id`` so multiple engines (e.g.
  faster_whisper + the future crisper_whisper) can coexist in the cache.
- ``_impl_name()`` no longer uses ``isinstance(engine, FasterWhisperAsrEngine)``
  (we don't import that class anymore). Instead it reads the engine's
  ``__engine_id__`` class attribute, falling back to the class name.

Design:
    - Engines are keyed by (mode, engine_type[, engine_id]). Each mode uses
      a specific set of engines, so the cache key ensures the right engine
      is returned. ASR cache keys additionally include the engine_id.
    - The pool is thread-safe (a threading.Lock guards the cache dict).
    - Engines are checked with is_ready() before reuse. If an engine was
      unloaded (e.g. by a GPU error), it is reloaded.
    - The pool is a singleton - one instance per process, shared by the
      Transcription page, Live page, and any future consumers.

Usage:
    from .engine_pool import engine_pool

    # In the pipeline worker:
    vad = engine_pool.get_vad(mode, status_callback)
    asr = engine_pool.get_asr(mode, status_callback, engine_id="faster_whisper")
    alignment = engine_pool.get_alignment(mode, status_callback)
    speaker = engine_pool.get_speaker(mode, status_callback)

    # When the user wants to free GPU memory (e.g. Settings -> Clear Cache):
    engine_pool.unload_all()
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

# NOTE: FasterWhisperAsrEngine is NO LONGER imported directly here in V2.2
# (ModularASR-Registry-Capabilities). It is constructed indirectly through
# AsrEngineRegistry.create(engine_id) inside get_asr()'s factory closure.
# Importing it lazily avoids a circular import at module-load time
# (asr/__init__.py → asr/engines/__init__.py → asr/engines/faster_whisper/__init__.py
# → asr/engines/faster_whisper/engine.py → pipeline.engines → ...).
#
# The legacy import path ``pipeline/adapters/faster_whisper_asr_engine.py``
# still works (it's now a thin re-export shim that imports from
# ``asr/engines/faster_whisper/engine.py``).
#
# WhisperAsrEngine (transformers-based) is intentionally NOT imported
# in M3 — replaced by FasterWhisperAsrEngine. The file still exists for
# backwards-compat / fallback, but is no longer used by the pool.
# Wav2Vec2AlignmentEngine is also intentionally NOT imported — the alignment
# stage was removed (faster-whisper provides word_timestamps natively).
# MossAsrEngine was DELETED in V2.1 (RemoveMOSS-Complete) — the only ASR
# engine now is FasterWhisperAsrEngine (constructed via the registry).

logger = logging.getLogger(__name__)

# Type alias for the status callback (emits a status message to the UI)
StatusCallback = Callable[[str], None]


class EnginePool:
    """Thread-safe singleton cache of loaded pipeline engines.

    Engines are loaded once and reused across pipeline runs. This saves
    3-5 seconds of model loading on every run after the first.

    The pool is keyed by (mode, engine_type). Since V2.1 (RemoveMOSS-Complete)
    there is exactly ONE user-facing mode — ``whisper_diarization`` — which
    uses Faster-Whisper + Pyannote. The legacy ``whisper_only`` and
    ``moss_e2e`` keys are kept as deprecated backwards-compat aliases so any
    old saved ``transcription_mode`` value still gets the same Faster-Whisper
    engine as ``whisper_diarization``.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._engines: dict[str, object] = {}
        # Track which engines fell back to pass-through (with error details)
        # so the UI warning dialog can still show the real cause.
        self._fallback_errors: dict[str, tuple[str, str]] = {}

    def _key(self, mode: str, engine_type: str) -> str:
        """Build a cache key.

        Since V2.1 there is only ONE real ASR engine (FasterWhisperAsrEngine),
        so all of the legacy mode keys (``whisper_diarization``, the deprecated
        ``whisper_only``, and the now-removed ``moss_e2e``) normalize to the
        same ``faster_whisper_asr`` cache key. This keeps any code path that
        still passes a legacy key (e.g. an old saved ``transcription_mode``
        value restored from settings, or a stale EnginePool cache entry)
        working unchanged.
        """
        if engine_type == "asr" and mode in ("whisper_diarization", "whisper_only", "moss_e2e"):
            return "faster_whisper_asr"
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
        "faster-whisper" / "pass-through" / etc. If the real engine fails to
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
                    fb = fallback_factory()
                    if hasattr(fb, "initialize"):
                        fb.initialize()
                    self._engines[key] = fb
                    return fb, fallback_name
                raise

    @staticmethod
    def _impl_name(engine: object, engine_type: str, fallback_name: str) -> str:
        """Determine the implementation name from the engine type.

        V2.2 (ModularASR-Registry-Capabilities): the ``FasterWhisperAsrEngine``
        isinstance check was REMOVED — the class is no longer imported here
        (it's constructed via the registry). Instead, registry-backed ASR
        engines carry a ``__engine_id__`` class attribute (e.g.
        ``"faster_whisper"``) which we read directly. The Silero and Pyannote
        isinstance checks are kept because those engines are still imported
        directly here (they're not yet in the registry).
        """
        if fallback_name != "pass-through":
            # Already fell back
            return fallback_name
        # Map engine class to impl name (for engines still imported directly).
        if isinstance(engine, SileroVadEngine):
            return "silero"
        if isinstance(engine, PyannoteSpeakerEngine):
            return "pyannote"
        # V2.2: registry-backed engines declare their impl name via
        # __engine_id__. FasterWhisperAsrEngine sets this to "faster_whisper".
        # We expose it to the UI verbatim (the UI treats it as an opaque
        # impl-name string for the engine-status dict).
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
        engine_id: str = "faster_whisper",
        model_size: Optional[str] = None,
    ):
        """Get the ASR engine. Uses the registry to construct the engine.

        Args:
            mode: pipeline mode (kept for backwards-compat, currently always
                normalized to ``"whisper_diarization"``)
            status_cb: status callback for UI updates
            engine_id: which ASR engine to use (e.g. ``"faster_whisper"``,
                the future ``"crisper_whisper"``). Defaults to
                ``"faster_whisper"``. The registry must have this engine
                registered (see ``asr/engines/__init__.py``).
            model_size: V2.4 (Issue 4 — Fix-CW-Speakers-UI-Quality). Optional
                engine-specific model size label (currently only CrisperWhisper
                honors it — one of "large" / "turbo" / "medium" / "small").
                The pool calls ``engine.set_model_size(model_size)`` on the
                freshly-constructed engine BEFORE ``load()`` so the right HF
                repo is pulled. The cache key includes the size so different
                sizes don't collide (switching from "large" to "turbo" loads
                the new model without evicting the cached "large" instance).
                ``None`` / unrecognised → engine default (CrisperWhisper:
                "large").

        V2.2 (ModularASR-Registry-Capabilities): the previous hardcoded
        ``engine_factory=FasterWhisperAsrEngine`` was replaced by a lazy
        factory closure that calls ``AsrEngineRegistry.create(engine_id)``.
        The lazy import is important — importing ``vibevoice.asr.registry``
        triggers ``asr/__init__.py`` → ``asr/engines/__init__.py`` → engine
        package registration. By deferring this to first use, we avoid
        circular imports at module-load time.

        The cache key includes the ``engine_id`` so multiple engines can
        coexist in the cache (e.g. user switches between faster_whisper and
        crisper_whisper without reloading either).

        V2.4 (Issue 4): the cache key ALSO includes the ``model_size`` so the
        same engine at different sizes coexists (e.g. user switches between
        CrisperWhisper Large and Turbo without reloading either).

        Accepts the deprecated ``whisper_only`` and ``moss_e2e`` mode keys
        as synonyms for ``whisper_diarization`` — all three normalize to the
        same engine selection (legacy saved-settings compatibility).

        ASR has no pass-through — failure is fatal (raises).
        """
        # Normalize mode for backwards-compat (old saved settings may have
        # "moss_e2e" etc.).
        if mode in ("whisper_diarization", "whisper_only", "moss_e2e"):
            normalized_mode = "whisper_diarization"
        else:
            normalized_mode = mode

        # Cache key includes engine_id (and model_size when explicitly set)
        # so different engines / sizes don't collide. When no model_size is
        # passed (the common case — faster_whisper never sets one), the key
        # collapses to ``f"{engine_id}_asr"`` which matches the pre-V2.4
        # format — so existing faster_whisper callers keep producing the same
        # ``"faster_whisper_asr"`` cache key they always have (no cache
        # invalidation on upgrade). When a size IS passed (CrisperWhisper),
        # each size gets its own cache entry — switching from "large" to
        # "turbo" loads the new model without evicting the cached "large"
        # instance.
        if model_size:
            key = f"{engine_id}_{model_size}_asr"
        else:
            key = f"{engine_id}_asr"

        def factory():
            # Lazy import — triggers engine registration on first use.
            from ..asr.registry import AsrEngineRegistry
            engine = AsrEngineRegistry.create(engine_id)
            # V2.4 (Issue 4): apply the model size BEFORE load() so the right
            # HF repo is fetched. Only engines that expose set_model_size()
            # honor this (currently CrisperWhisper). Faster-Whisper silently
            # ignores it (its model_id is set at construction time via the
            # model registry, not via this mechanism).
            if model_size and hasattr(engine, "set_model_size"):
                engine.set_model_size(model_size)
            return engine

        engine, impl = self._get_or_load(
            key,
            engine_factory=factory,
            load_fn=lambda e: e.load(),
            status_cb=status_cb,
            engine_type=f"{engine_id} ASR model",
            fallback_factory=None,  # ASR has no pass-through - failure is fatal
            fallback_name=engine_id,
        )
        return engine, impl

    def get_alignment(self, mode: str, status_cb: Optional[StatusCallback] = None):
        """Get the alignment engine.

        M3: ALWAYS returns PassthroughAlignmentEngine. The wav2vec2 alignment
        stage was removed — faster-whisper provides word_timestamps natively,
        making a separate alignment pass redundant and slow.
        """
        pt = PassthroughAlignmentEngine()
        pt.initialize()
        return pt, "pass-through"

    def get_speaker(self, mode: str, status_cb: Optional[StatusCallback] = None):
        """Get the speaker engine.

        Pyannote for ``whisper_diarization`` (the only real mode since V2.1).
        Pass-through for the deprecated ``whisper_only`` / ``moss_e2e`` legacy
        keys (which EnginePool normalizes to Faster-Whisper anyway — they only
        reach this branch if a stale caller passes them).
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

        Returns a dict like {"faster_whisper_asr": "ready",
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

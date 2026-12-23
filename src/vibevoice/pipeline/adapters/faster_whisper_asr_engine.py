"""Backwards-compat shim — the engine has moved to asr/engines/faster_whisper/engine.py.

V2.2 (ModularASR-Registry-Capabilities): the FasterWhisperAsrEngine class was
RELOCATED from this file (``pipeline/adapters/faster_whisper_asr_engine.py``)
to ``asr/engines/faster_whisper/engine.py`` so it can be a first-class member
of the pluggable ASR engine registry. The engine class itself is unchanged —
only its import path moved.

This file re-exports the class so existing imports continue to work:

    from vibevoice.pipeline.adapters.faster_whisper_asr_engine import (
        FasterWhisperAsrEngine,
    )

New code should import from the new location instead:

    from vibevoice.asr.engines.faster_whisper.engine import FasterWhisperAsrEngine

Or, better, construct via the registry (no direct class import needed):

    from vibevoice.asr.registry import AsrEngineRegistry
    engine = AsrEngineRegistry.create("faster_whisper")

The EnginePool now uses the registry path — it no longer imports this shim.
"""
from ...asr.engines.faster_whisper.engine import FasterWhisperAsrEngine

__all__ = ["FasterWhisperAsrEngine"]

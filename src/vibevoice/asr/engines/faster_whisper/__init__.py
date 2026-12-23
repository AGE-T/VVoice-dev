"""Faster-Whisper ASR engine (CTranslate2 backend).

Registers the "faster_whisper" engine with the AsrEngineRegistry.

V2.2 (ModularASR-Registry-Capabilities): this package was created by relocating
the previously-monolithic FasterWhisperAsrEngine out of
``pipeline/adapters/faster_whisper_asr_engine.py`` (now a thin re-export shim)
into the pluggable ``asr/engines/`` package. The engine class itself is
unchanged — only its import path moved. EnginePool now constructs it via
``AsrEngineRegistry.create("faster_whisper")`` instead of importing it directly.
"""
from ...registry import AsrEngineRegistry, AsrEngineFactory
from ...pipeline_types_bridge import EngineCapabilities
from .engine import FasterWhisperAsrEngine
from .capabilities import FASTER_WHISPER_CAPABILITIES

AsrEngineRegistry.register(AsrEngineFactory(
    engine_id="faster_whisper",
    display_name="Faster-Whisper (CT2)",
    factory=FasterWhisperAsrEngine,
    capabilities=FASTER_WHISPER_CAPABILITIES,
    description=(
        "CTranslate2-backed Whisper Large V3 Turbo. INT8 quantization. "
        "Native word timestamps. Built-in VAD filter."
    ),
    default_model_id="deepdml/faster-whisper-large-v3-turbo-ct2",
))

__all__: list[str] = []

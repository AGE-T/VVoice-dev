"""Faster-Whisper ASR engine (CTranslate2 backend).

Registers the "faster_whisper" engine with the AsrEngineRegistry.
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

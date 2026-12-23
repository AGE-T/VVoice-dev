"""CrisperWhisper ASR engine.

Registers the "crisper_whisper" engine with the AsrEngineRegistry.
Uses the transformers backend (Windows-compatible; ct2 is Linux-only).

V2.3 (CrisperWhisper-Engine): added as the second first-class ASR backend
alongside faster-whisper. The engine package is self-contained — its
__init__.py imports only stdlib + the bridge + sibling modules, so importing
this package succeeds even when the `crisperwhisper` PyPI package is NOT
installed. Registration always happens; `initialize()` raises a clear
EngineLoadError with install instructions when the user actually tries to
use the engine.
"""
from ...registry import AsrEngineRegistry, AsrEngineFactory
from ...pipeline_types_bridge import EngineCapabilities
from .engine import CrisperWhisperAsrEngine
from .capabilities import CRISPER_WHISPER_CAPABILITIES

AsrEngineRegistry.register(AsrEngineFactory(
    engine_id="crisper_whisper",
    display_name="CrisperWhisper 2.0",
    factory=CrisperWhisperAsrEngine,
    capabilities=CRISPER_WHISPER_CAPABILITIES,
    description="CrisperWhisper 2.0 Large. Verbatim/intended modes. Supervised "
                "cross-attention word timestamps (~30ms boundary error). Conditional "
                "continuation longform. Built-in hallucination mitigation. "
                "Transformers backend (Windows-compatible).",
    default_model_id="nyralabs/CrisperWhisper2.0_large",
))

__all__: list[str] = []

"""Re-exports pipeline types for use by engine modules.

Engine modules live under asr/engines/ and need to import from pipeline/types.py.
This bridge provides a stable import path: `from ...pipeline_types_bridge import ...`
regardless of how the pipeline package is structured internally.

V2.2 (ModularASR-Registry-Capabilities): the engine package layout is
``asr/engines/<name>/`` — three levels below the ``asr`` package — so a
``from ...pipeline_types_bridge import X`` statement from any engine module
resolves to ``asr.pipeline_types_bridge`` (this file), which then re-exports
from ``vibevoice.pipeline.types``.
"""
from ..pipeline.types import (
    EngineCapabilities,
    EngineInfo,
    TranscriptSegment,
    AsrOptions,
    CancelToken,
)

__all__ = [
    "EngineCapabilities",
    "EngineInfo",
    "TranscriptSegment",
    "AsrOptions",
    "CancelToken",
]

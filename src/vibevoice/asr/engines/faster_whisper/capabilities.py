"""Capabilities declared for the faster-whisper engine.

V2.2 (ModularASR-Registry-Capabilities): each ASR engine ships a constant
``EngineCapabilities`` instance describing what it can do. The UI reads these
flags (via AsrEngineRegistry.get_capabilities) to show/hide options — it never
checks engine names directly.

These flags reflect the actual behavior of CTranslate2-backed Whisper Large V3
Turbo as exposed by faster-whisper's ``WhisperModel.transcribe()`` API.
"""
from ...pipeline_types_bridge import EngineCapabilities

FASTER_WHISPER_CAPABILITIES = EngineCapabilities(
    supports_word_timestamps=True,
    supports_confidence=True,
    supports_language_detection=True,
    supports_vad=True,
    supports_verbatim=False,          # Whisper style is uncontrolled
    supports_intended=False,
    supports_translate=True,
    supports_hotwords=False,          # via initial_prompt, but not true hotword boosting
    supports_initial_prompt=True,
    supports_live=True,
    supports_streaming=False,
    supports_longform=False,          # independent chunks, no continuation
    supports_hallucination_mitigation=False,  # no built-in loop detection
)

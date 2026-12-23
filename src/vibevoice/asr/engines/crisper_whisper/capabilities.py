"""Capabilities declared for the CrisperWhisper engine.

V2.3 (CrisperWhisper-Engine): CrisperWhisper 2.0 is a supervised fine-tune of
Whisper Large that exposes a richer API surface than faster-whisper — most
notably explicit verbatim/intended modes, supervised cross-attention word
timestamps, conditional-continuation longform, and built-in hallucination
mitigation. It does NOT support translation, hotwords (standard models only),
or an initial_prompt parameter.

The UI reads these flags (via AsrEngineRegistry.get_capabilities) to
show/hide options — it never checks engine names directly. When the user
selects "CrisperWhisper 2.0" in the engine picker, the UI will show the
verbatim/intended toggle and the longform indicator, and hide the translate
task and the hotwords field.
"""
from ...pipeline_types_bridge import EngineCapabilities

CRISPER_WHISPER_CAPABILITIES = EngineCapabilities(
    supports_word_timestamps=True,       # supervised cross-attention, ~30ms error
    supports_confidence=False,           # no per-segment confidence in the API
    supports_language_detection=True,    # auto-detects spoken language
    supports_vad=False,                  # no built-in VAD (uses mel-energy internally for longform)
    supports_verbatim=True,              # explicit verbatim mode (preserve disfluencies)
    supports_intended=True,              # explicit intended mode (clean, formatted)
    supports_translate=False,            # no translation mode
    supports_hotwords=False,             # Pro models only (standard models can't use hotwords)
    supports_initial_prompt=False,       # not in the public API
    supports_live=True,                  # can transcribe chunks incrementally
    supports_streaming=False,            # no true streaming (batch only)
    supports_longform=True,              # conditional continuation for audio >30s
    supports_hallucination_mitigation=True,  # built-in n-gram loop detection + repair
)

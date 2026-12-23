"""CrisperWhisper-specific configuration.

These options are owned by the engine module. They flow from the UI →
PipelineWorker → AsrOptions (via the advanced_options dict) → here.

V2.3 (CrisperWhisper-Engine): CrisperWhisper's `transcribe()` API exposes a
different parameter set than faster-whisper (mode, longform_strategy,
hallucination_mitigation, etc.). Rather than overload the shared AsrOptions
dataclass with CrisperWhisper-specific fields, this engine owns its own
config object. Future UI work can populate CrisperWhisperConfig from the
advanced_options dict on AsrOptions; for now the defaults below are sensible
and the engine uses them directly.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class CrisperWhisperConfig:
    """Configuration for CrisperWhisper transcription.

    These map to CrisperWhisper's model.transcribe() parameters.
    Only user-facing options are here — internal parameters (like context_words,
    timestamp_aware_drop) use sensible defaults and are not exposed.
    """
    # Model selection
    model_size: str = "large"              # "large", "turbo", "medium", "small"
    backend: str = "transformers"         # "auto", "ct2", "transformers" (Windows = transformers)

    # Transcription mode
    mode: str = "verbatim"                # "verbatim" (preserve disfluencies) or "intended" (clean)

    # Timestamps
    word_timestamps: bool = True          # supervised cross-attention word timings

    # Longform
    longform_strategy: str = "continuation"  # "continuation" (best), "chunked_lcs", "token_lcs"

    # Robustness
    hallucination_mitigation: bool = True   # n-gram loop detection + repair
    temperature_fallback: bool = True       # re-decode with higher temp on collapse
    early_eot_recovery: bool = True         # recover from premature end-of-text

    # Performance (ct2 only — ignored on transformers backend)
    speculative_decoding: bool = False
    draft_model: Optional[str] = None       # "turbo" for speculative decoding
    compute_type: str = "float16"           # "float16", "int8_float16"

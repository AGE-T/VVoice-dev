"""
VibeVoice Studio — Model Registry (Python)

The single source of truth for the ASR models the application knows about.

PIPELINE CONTEXT
----------------
VibeVoice Studio is a pipeline-based speech studio:

    VAD -> ASR -> Speaker -> Transcript Builder -> Export

This registry covers ONLY the ASR stage. The other pipeline stages
have their own engines:

    VAD:        Silero VAD (auto-loaded from torch.hub)
    Speaker:    Pyannote 3.1 (requires a HuggingFace token)
    Export:     Multi-format (TXT/SRT/JSON/VTT/CSV/MD/DOCX)

V2.3 (CrisperWhisper-Engine): the registry now has TWO ASR models:

    1. Whisper Large V3 Turbo (CTranslate2) — fast, accurate, word timestamps.
       The DEFAULT_MODEL_ID — faster-whisper remains the primary engine.
    2. CrisperWhisper 2.0 Large — verbatim/intended modes, supervised
       cross-attention word timestamps (~30ms boundary error), conditional
       continuation longform, built-in hallucination mitigation. ~2 GB BF16.
       The user opts in by switching the engine selector to CrisperWhisper.

The legacy MOSS Transcribe-Diarize entry was removed because the MOSS engine
caused sampling crashes and adapter issues. Diarization is now provided by
the Pyannote speaker stage in the whisper_diarization mode, with word-level
speaker assignment via the M2 algorithm.

Adding a new ASR model = adding one entry here + an adapter. No GUI changes.
"""
from __future__ import annotations
from .types import AsrEngineId, AsrModelMeta

DEFAULT_MODEL_ID = "whisper-large-v3-turbo"

MODEL_REGISTRY: list[AsrModelMeta] = [
    # === Whisper Large V3 Turbo (CTranslate2 — primary, default model) ===
    # OpenAI Whisper distilled. 809M params. 99 languages incl. Hungarian.
    # 8x faster than Large V3. Translation to English. Word timestamps.
    # Loaded via FasterWhisperAsrEngine using the deepdml/faster-whisper-large-v3-turbo-ct2
    # CTranslate2 checkpoint (int8 quantization on CUDA).
    AsrModelMeta(
        id="whisper-large-v3-turbo",
        name="Whisper Large V3 Turbo",
        description="OpenAI Whisper distilled. 809M params. 99 languages incl. Hungarian. "
                    "8x faster than Large V3. Translation to English. Word timestamps.",
        engine=AsrEngineId.WHISPER,
        size_bytes=int(1.5 * 1024**3),
        quantization="FP16",
        available=True,
        offline=True,
        languages=["auto", "en", "zh", "es", "fr", "de", "ja", "ko", "ru", "ar", "hi",
                   "pt", "it", "hu", "nl", "pl", "cs", "sk", "ro", "el", "sv", "da",
                   "fi", "no", "tr", "uk", "vi", "th", "id", "ms", "tl", "fa", "he",
                   "ca", "ta", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu",
                   "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa",
                   "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd",
                   "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt",
                   "sa", "lb", "my", "bo", "mg", "as", "tt", "haw", "ln", "ha", "ba",
                   "jw", "su", "la", "mi", "cy", "ml", "te", "lv", "bg", "lt", "hr"],
        gated=False,
        hf_repo_id="openai/whisper-large-v3-turbo",
        supports_diarization=False,
        supports_hotwords=False,
        supports_translate=True,
        supports_word_timestamps=True,
    ),

    # === CrisperWhisper 2.0 Large (verbatim + intended modes) ===
    # V2.3 (CrisperWhisper-Engine): alternative ASR engine for users who
    # need verbatim transcription (fillers, stutters, vocal events) or
    # clean intended output. Supervised cross-attention word timestamps
    # (~30ms boundary error) are more accurate than faster-whisper's.
    # Conditional continuation longform + built-in hallucination mitigation.
    # 50+ languages. Loaded via CrisperWhisperAsrEngine against the
    # nyralabs/CrisperWhisper2.0_large HuggingFace checkpoint (BF16).
    AsrModelMeta(
        id="crisperwhisper-large",
        name="CrisperWhisper 2.0 Large",
        description="Verbatim/intended transcription with supervised cross-attention "
                    "word timestamps (~30ms boundary error). Conditional continuation "
                    "longform. Built-in hallucination mitigation. 50+ languages.",
        engine=AsrEngineId.CRISPER_WHISPER,
        size_bytes=int(2.0 * 1024**3),  # ~2GB
        quantization="BF16",
        available=True,
        offline=True,
        languages=["auto", "en", "de", "hu", "es", "fr", "ja", "ko", "ru", "ar", "hi",
                   "pt", "it", "nl", "pl", "cs", "sk", "ro", "el", "sv", "da", "fi", "no",
                   "tr", "uk", "vi", "th", "id", "ms"],
        gated=False,
        hf_repo_id="nyralabs/CrisperWhisper2.0_large",
        supports_diarization=False,   # diarization is Pyannote's job, not the ASR engine's
        supports_hotwords=False,      # Pro models only
        supports_translate=False,
        supports_word_timestamps=True,
    ),
]


def get_model_meta(model_id: str) -> AsrModelMeta | None:
    for m in MODEL_REGISTRY:
        if m.id == model_id:
            return m
    return None

def get_available_models() -> list[AsrModelMeta]:
    return [m for m in MODEL_REGISTRY if m.available]

def get_all_models() -> list[AsrModelMeta]:
    return list(MODEL_REGISTRY)

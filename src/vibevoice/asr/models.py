"""The speech model that the application uses."""
from __future__ import annotations

from .engines.canary.engine import LANGUAGES, MODEL_ID
from .types import AsrEngineId, AsrModelMeta

DEFAULT_MODEL_ID = "canary-1b-v2"

MODEL_REGISTRY: list[AsrModelMeta] = [
    AsrModelMeta(
        id=DEFAULT_MODEL_ID,
        name="Canary 1B v2",
        description="NVIDIA Canary, 25 European languages including Hungarian. "
                    "Word times. Can translate to English.",
        engine=AsrEngineId.CANARY,
        size_bytes=3_918_500_000,
        quantization="BF16",
        available=True,
        offline=True,
        languages=["auto", *LANGUAGES],
        gated=False,
        hf_repo_id=MODEL_ID,
        supports_diarization=False,   # that is Pyannote's work
        supports_hotwords=False,
        supports_translate=True,
        supports_word_timestamps=True,
    ),
]


def get_model_meta(model_id: str) -> AsrModelMeta | None:
    return next((m for m in MODEL_REGISTRY if m.id == model_id), None)


def get_available_models() -> list[AsrModelMeta]:
    return [m for m in MODEL_REGISTRY if m.available]


def get_all_models() -> list[AsrModelMeta]:
    return list(MODEL_REGISTRY)

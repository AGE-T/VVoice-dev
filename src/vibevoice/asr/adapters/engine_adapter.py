"""Lets the Models page load and unload the engine that transcription uses."""
from __future__ import annotations

import asyncio

from ..types import AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta


class EngineAdapter(AsrAdapter):
    """A view of the shared engine: the model is never in memory twice."""

    def __init__(self, meta: AsrModelMeta) -> None:
        self._meta = meta
        self._busy: AsrAdapterState | None = None

    @property
    def meta(self) -> AsrModelMeta:
        return self._meta

    def get_state(self) -> AsrAdapterState:
        from ...pipeline.engine_pool import engine_pool
        if self._busy is not None:
            return self._busy
        loaded = engine_pool.is_cached("whisper_diarization", "asr")
        return AsrAdapterState.READY if loaded else AsrAdapterState.UNLOADED

    async def load(self, on_progress=None) -> None:
        from ...downloaders.huggingface_downloader import is_model_cached
        from ...pipeline.engine_pool import engine_pool
        if self._busy is not None and self._busy != AsrAdapterState.ERROR:
            return
        cached = is_model_cached(self._meta.hf_repo_id)
        self._busy = AsrAdapterState.LOADING if cached else AsrAdapterState.DOWNLOADING
        try:
            if on_progress:
                on_progress(AsrLoadStage(0, 1, "Loading" if cached else "Downloading and loading", 0.0))
            await asyncio.to_thread(engine_pool.get_asr)
            self._busy = None
            if on_progress:
                on_progress(AsrLoadStage(0, 1, "Ready", 100.0))
        except Exception:
            self._busy = AsrAdapterState.ERROR
            raise

    async def unload(self) -> None:
        from ...pipeline.engine_pool import engine_pool
        engine_pool.unload_asr()
        self._busy = None

    async def transcribe(self, audio_path, options):
        raise NotImplementedError("Transcription runs through the pipeline")
